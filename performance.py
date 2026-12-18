"""
Stratégie à partir des prévisions du modèle + mesures de performance.

    from performance import cours_cloture, strategie, evaluer, graphique

    close = cours_cloture(prices)                         # dates x titres
    p = predict(model, loaders["test"])                   # index (date, ticker)
    S = strategie(p, close)                               # poids, rendements, benchmark
    tableau = evaluer(S, close, p)                        # toutes les mesures
    graphique(S)                                          # stratégie vs benchmark

Conventions :
  - la prévision datée t est connue à la clôture de t ; la position est prise à cette
    clôture et gagne le rendement de t à t+1 ;
  - benchmark = achat-conservation (buy & hold) équipondéré des mêmes titres, acheté le
    premier jour de la période et jamais rééquilibré ;
  - toutes les mesures sont calculées sur des rendements QUOTIDIENS (252 séances par an).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

AN = 252


# ---------------------------------------------------------------------------
# 1. Les cours
# ---------------------------------------------------------------------------
def cours_cloture(prices) -> pd.DataFrame:
    """Clôtures en tableau dates x titres, quel que soit le format de `prices`."""
    def _cl(x):
        if isinstance(x, pd.Series):
            return x
        for c in ("Adj Close", "Close", "close"):
            if c in x.columns.get_level_values(0):
                v = x[c]
                return v.squeeze("columns") if isinstance(v, pd.DataFrame) and v.shape[1] == 1 else v
        raise KeyError(f"Pas de colonne Close dans {list(x.columns)[:10]}")

    if isinstance(prices, dict):
        cle = next((c for c in ("Adj Close", "Close", "close") if c in prices), None)
        close = prices[cle].copy() if cle else pd.DataFrame({t: _cl(v) for t, v in prices.items()})
    elif isinstance(prices.index, pd.MultiIndex):                      # format long
        close = _cl(prices).unstack("ticker")
    else:
        close = _cl(prices) if isinstance(prices.columns, pd.MultiIndex) else prices.copy()
    close.index = pd.to_datetime(close.index)
    if close.index.tz is not None:
        close.index = close.index.tz_localize(None)
    return close.sort_index().astype(float)


# ---------------------------------------------------------------------------
# 2. De la prévision aux poids, puis aux rendements
# ---------------------------------------------------------------------------
def strategie(pred: pd.DataFrame, close: pd.DataFrame, col: str | None = None,
              regle: str = "signe", sens: str = "long_short", vol_cible: float = 0.15,
              span_vol: int = 60, levier_max: float = 2.0, couts_bps: float = 0.0) -> dict:
    """Construit les poids du portefeuille à partir des prévisions.

    regle : "signe" -> signal = +1 si prévision > 0, -1 sinon (Moskowitz et al., 2012)
            "rang"  -> signal = rang du jour ramené entre -1 et +1 (le meilleur titre = +1)
    sens  : "long_short" ou "long_only" (signal négatif ramené à 0 = cash)
    vol_cible : poids_i = signal_i x (vol_cible / vol_i) / N  (convention de Lim et al., 2019).
                Chaque ligne a la même vol (vol_cible / N) ; la vol du portefeuille est donc
                plus basse que vol_cible, car les titres ne bougent pas tous ensemble.
    levier_max : plafond de l'exposition brute (somme des |poids|)
    couts_bps  : frais en points de base, appliqués au montant échangé
    """
    col = col or next(c for c in pred.columns if c not in ("target", "y"))
    p = pred[col].copy()
    p.index = p.index.set_names(["date", "ticker"])
    s = p.unstack("ticker").sort_index()
    s.index = pd.to_datetime(s.index)

    if regle == "signe":
        sig = np.sign(s)
    elif regle == "rang":
        sig = s.rank(axis=1, pct=True)
        sig = 2 * (sig - sig.min(axis=1).values[:, None]) / \
            (sig.max(axis=1) - sig.min(axis=1)).replace(0, np.nan).values[:, None] - 1
    else:
        raise ValueError("regle = 'signe' ou 'rang'")
    if sens == "long_only":
        sig = sig.clip(lower=0)

    close = close.reindex(columns=s.columns)
    r = close.pct_change(fill_method=None)
    vol = np.log(close).diff().ewm(span=span_vol, min_periods=20).std() * np.sqrt(AN)
    vol = vol.reindex(s.index)
    n = s.notna().sum(axis=1)
    w = (sig * (vol_cible / vol)).div(n, axis=0).fillna(0.0)
    brut = w.abs().sum(axis=1)
    w = w.mul((levier_max / brut).clip(upper=1.0).fillna(1.0), axis=0)

    # Rendement : poids décidés en t, appliqués au rendement de t à t+1
    dates = s.index
    r_suiv = r.reindex(close.index).shift(-1).reindex(dates).fillna(0.0)
    brut_r = (w * r_suiv).sum(axis=1)
    echange = w.diff().abs().sum(axis=1)
    echange.iloc[0] = w.iloc[0].abs().sum()                   # constitution du portefeuille
    net = brut_r - echange * couts_bps / 1e4
    net.index = _jour_suivant(close.index, dates)              # date où le gain est encaissé
    net = net.iloc[:-1]                                        # dernier jour : futur inconnu

    # Benchmark : buy & hold équipondéré, acheté à la clôture du premier jour
    c = close.loc[dates[0]:].ffill()
    presents = c.columns[c.iloc[0].notna()]
    v_b = (c[presents] / c[presents].iloc[0]).mean(axis=1)
    r_b = v_b.pct_change().reindex(net.index).fillna(0.0)

    return {"poids": w, "rendement": net, "benchmark": r_b, "echange": echange,
            "col": col, "regle": regle, "sens": sens}


def _jour_suivant(index_complet, dates):
    pos = index_complet.get_indexer(dates)
    pos = np.minimum(pos + 1, len(index_complet) - 1)
    return index_complet[pos]


# ---------------------------------------------------------------------------
# 3. Les mesures
# ---------------------------------------------------------------------------
def t_stat_hac(x: pd.Series, lags: int | None = None) -> float:
    """t de Student de la moyenne de x, corrigé de l'autocorrélation et de
    l'hétéroscédasticité (Newey-West, noyau de Bartlett)."""
    x = pd.Series(x).dropna().to_numpy()
    n = len(x)
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    e = x - x.mean()
    lrv = e @ e / n
    for l in range(1, lags + 1):
        lrv += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return x.mean() / np.sqrt(lrv / n)


def alpha_hac(r: pd.Series, rb: pd.Series, lags: int | None = None) -> tuple[float, float, float]:
    """Régression r = alpha + beta x r_B&H + e, écarts-types de Newey-West.
    Renvoie (alpha annualisé, beta, t-stat HAC de l'alpha)."""
    j = pd.concat([r, rb], axis=1).dropna().to_numpy()
    y, x = j[:, 0], j[:, 1]
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    u = y - X @ b
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    g = X * u[:, None]
    S = g.T @ g
    for l in range(1, lags + 1):
        G = g[l:].T @ g[:-l]
        S += (1 - l / (lags + 1)) * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    return b[0] * AN, b[1], b[0] / np.sqrt(V[0, 0])


def _mesures_rendement(r: pd.Series, capital: float, niveau_cvar: float) -> dict:
    v = (1 + r).cumprod()
    annees = len(r) / AN
    cagr = v.iloc[-1] ** (1 / annees) - 1
    mdd = (v / v.cummax() - 1).min()
    q = r.quantile(niveau_cvar)
    return {
        "CAGR": cagr,
        "Volatilité annuelle": r.std() * np.sqrt(AN),
        "Sharpe": r.mean() / r.std() * np.sqrt(AN),
        "Max drawdown": mdd,
        "Calmar (CAGR / |MDD|)": cagr / abs(mdd) if mdd < 0 else np.nan,
        f"CVaR {niveau_cvar:.0%} (perte moyenne des pires jours)": r[r <= q].mean(),
        "P&L (€)": capital * (v.iloc[-1] - 1),
        "Valeur finale (€)": capital * v.iloc[-1],
    }


def evaluer(S: dict, close: pd.DataFrame, pred: pd.DataFrame | None = None,
            horizon: int = 1, capital: float = 100_000, niveau_cvar: float = 0.05,
            lags: int | None = None, afficher: bool = True) -> pd.DataFrame:
    """Toutes les mesures, stratégie et benchmark côte à côte.

    S     : sortie de strategie()
    pred  : prévisions (pour le taux de bon signe) ; sinon S['col'] n'est pas utilisée
    horizon : horizon de la prévision, pour le taux de bon signe
    """
    r, rb = S["rendement"], S["benchmark"]
    d = r - rb
    st = _mesures_rendement(r, capital, niveau_cvar)
    bh = _mesures_rendement(rb, capital, niveau_cvar)

    st["Information ratio (vs B&H)"] = d.mean() / d.std() * np.sqrt(AN)
    st["t-stat HAC (rendement - B&H)"] = t_stat_hac(d, lags)
    st["Corrélation (Pearson) avec le B&H"] = r.corr(rb)
    al, be, ta = alpha_hac(r, rb, lags)
    st["Bêta vs B&H"] = be
    st["Alpha annuel (après bêta)"] = al
    st["t-stat HAC de l'alpha"] = ta

    # Taux de bon signe : prévision vs rendement réalisé sur l'horizon, par (date, titre)
    if pred is not None:
        p = pred[S["col"]].copy()
        p.index = p.index.set_names(["date", "ticker"])
        fwd = (close.shift(-horizon) / close - 1).stack()
        fwd.index = fwd.index.set_names(["date", "ticker"])
        j = pd.concat([p.rename("p"), fwd.rename("r")], axis=1, join="inner").dropna()
        j = j[(j["p"] != 0) & (j["r"] != 0)]
        st["Hit rate (bon signe prévu)"] = (np.sign(j["p"]) == np.sign(j["r"])).mean()
        st["Hit rate : nb de prévisions"] = len(j)

    # Rotation (turnover)
    w = S["poids"]
    ech = S["echange"].iloc[1:]                       # sans la constitution du 1er jour
    brut = w.abs().sum(axis=1).iloc[:-1]
    v = (1 + r).cumprod().shift(1).fillna(1.0) * capital
    st["Turnover moyen / jour (Σ|Δw|, en % du capital)"] = ech.mean()
    st["Turnover annuel (x capital)"] = ech.mean() * AN
    st["Turnover / valeur de marché brute (par jour)"] = (ech / brut.reindex(ech.index)
                                                          .replace(0, np.nan)).mean()
    st["Montant échangé total (€)"] = float((S["echange"].to_numpy()[:len(v)] * v.to_numpy()).sum())
    st["Exposition brute moyenne"] = brut.mean()
    st["Exposition nette moyenne"] = w.sum(axis=1).mean()

    tab = pd.DataFrame({"Stratégie": pd.Series(st), "Buy & hold": pd.Series(bh)}).reindex(list(st))
    if afficher:
        print(f"\nPériode : {r.index[0].date()} -> {r.index[-1].date()}  "
              f"({len(r)} séances)   règle = {S['regle']}, {S['sens']}")
        print(_formater(tab).to_string())
    return tab


def _formater(tab: pd.DataFrame) -> pd.DataFrame:
    out = tab.astype(object).copy()
    for i in tab.index:
        for c in tab.columns:
            x = tab.loc[i, c]
            if pd.isna(x):
                out.loc[i, c] = ""
            elif "€" in i:
                out.loc[i, c] = f"{x:,.0f}".replace(",", " ")
            elif "nb de" in i:
                out.loc[i, c] = f"{x:,.0f}".replace(",", " ")
            elif i.startswith("Calmar"):
                out.loc[i, c] = f"{x:.2f}"
            elif any(k in i for k in ("CAGR", "Volatilité", "Alpha annuel", "drawdown", "CVaR", "Hit rate",
                                      "Turnover moyen", "valeur de marché")):
                out.loc[i, c] = f"{x:.2%}"
            else:
                out.loc[i, c] = f"{x:.2f}"
    return out


def pnl_par_annee(S: dict, capital: float = 100_000) -> pd.DataFrame:
    """P&L en euros, année par année (capital réinvesti)."""
    out = {}
    for nom, r in (("Stratégie", S["rendement"]), ("Buy & hold", S["benchmark"])):
        v = (1 + r).cumprod() * capital
        fin = v.groupby(v.index.year).last()
        debut = fin.shift(1).fillna(capital)
        out[nom] = fin - debut
    tab = pd.DataFrame(out)
    tab["Écart"] = tab["Stratégie"] - tab["Buy & hold"]
    return tab.round(0)


# ---------------------------------------------------------------------------
# 4. Graphique
# ---------------------------------------------------------------------------
def graphique(S: dict, capital: float = 100_000, fichier: str = "strategie_vs_bh.png"):
    import os
    import matplotlib.pyplot as plt

    R = pd.DataFrame({"Stratégie": S["rendement"], "Buy & hold": S["benchmark"]})
    V = (1 + R).cumprod() * capital
    P = V / V.cummax() - 1
    E = S["poids"].abs().sum(axis=1)

    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1.3, 1]})
    ax[0].plot(V.index, V["Buy & hold"], color="grey", label="Buy & hold équipondéré")
    ax[0].plot(V.index, V["Stratégie"], color="tab:blue", label="Stratégie")
    ax[0].set_ylabel("Valeur (€)")
    ax[0].set_title("Stratégie vs buy & hold")
    ax[0].legend(loc="upper left")
    ax[1].fill_between(P.index, P["Buy & hold"] * 100, 0, color="grey", alpha=0.4, label="Buy & hold")
    ax[1].plot(P.index, P["Stratégie"] * 100, color="tab:blue", label="Stratégie")
    ax[1].set_ylabel("Drawdown (%)")
    ax[1].legend(loc="lower left")
    ax[2].plot(E.index, E * 100, color="tab:orange")
    ax[2].set_ylabel("Expo. brute (%)")
    plt.tight_layout()
    chemin = os.path.abspath(fichier)
    fig.savefig(chemin, dpi=150)
    print("Graphique enregistré :", chemin)
    plt.show()
    return fig



# ---------------------------------------------------------------------------
# 5. Portefeuille de poches : seuils, plusieurs lignes par titre, stops, short
# ---------------------------------------------------------------------------
def strategie_lignes(pred: pd.DataFrame, close: pd.DataFrame, col: str | None = None,
                     seuil_achat: float = 0.05, seuil_sortie: float | None = 0.0,
                     sens: str = "long_only",
                     seuil_short: float = -0.05, seuil_rachat: float | None = 0.0,
                     stop: float | None = None, stop_atr: float | None = 2.0,
                     atr: pd.DataFrame | None = None, stop_suiveur: bool = False,
                     max_positions: int = 10, max_par_titre: int = 2, ecart_min: int = 3,
                     max_entrees_jour: int = 2,
                     taille: str = "egale", vol_cible: float = 0.15, span_vol: int = 60,
                     capital: float = 100_000, couts_bps: float = 5.0,
                     emprunt: float = 0.01, titres_entiers: bool = False) -> dict:
    """Portefeuille de poches (lignes), comme l'ancien backtest_portefeuille.

    Le capital est découpé en max_positions poches. Chaque soir t, au cours de clôture :
      1. STOPS      ligne par ligne, depuis son propre prix d'entrée :
                    - stop_atr=k (avec atr = tableau dates x titres) : achat vendu si
                      cours <= entrée - k x ATR du jour d'entrée ; short racheté si
                      cours >= entrée + k x ATR ;
                    - stop=0.08 : la même chose en pourcentage (8 %) ;
                    - stop_suiveur=True : le stop suit le plus haut (achat) ou le plus
                      bas (short) atteint depuis l'entrée.
                    None pour les deux = pas de stop.
      2. SIGNAL     achats : toutes les lignes du titre sont vendues si prévision < seuil_sortie ;
                    shorts : toutes rachetées si prévision > seuil_rachat.
                    None = sortie par le stop seulement.
      3. ENTRÉES    achat si prévision > seuil_achat ; short (sens="long_short") si
                    prévision < seuil_short. Une nouvelle poche est ouverte si le titre a
                    moins de max_par_titre lignes dans ce sens, que sa dernière entrée date
                    d'au moins ecart_min séances, qu'il reste une poche libre, et dans la
                    limite de max_entrees_jour par jour. Les prévisions les plus fortes
                    (en valeur absolue) passent en premier.
    Taille d'une poche : valeur du portefeuille / max_positions ("egale"), ou réduite selon
    la vol du titre ("vol"). Jamais plus que le capital disponible : pas de levier.
    Frais : couts_bps à chaque achat et vente. Short : emprunt (1 %/an) sur le montant shorté.
    Les seuils sont dans l'unité de la prévision (sigma si la cible est return_vol ;
    pour une probabilité, utiliser par ex. seuil_achat=0.55, seuil_short=0.45).
    Renvoie le même dictionnaire que strategie() + 'trades' (journal) et 'valeur'.
    """
    if sens not in ("long_only", "long_short"):
        raise ValueError("sens = 'long_only' ou 'long_short'")
    if stop_atr is not None and atr is None:
        raise ValueError("stop_atr demande le tableau atr (dates x titres), ou stop_atr=None")
    col = col or next(c for c in pred.columns if c not in ("target", "y"))
    p = pred[col].copy()
    p.index = p.index.set_names(["date", "ticker"])
    s = p.unstack("ticker").sort_index()
    s.index = pd.to_datetime(s.index)
    dates = s.index
    close = close.reindex(columns=s.columns)
    px = close.ffill().reindex(dates)
    vol = (np.log(close).diff().ewm(span=span_vol, min_periods=20).std() * np.sqrt(AN)).reindex(dates)
    if atr is not None:
        atr = atr.copy()
        atr.index = pd.to_datetime(atr.index)
        atr = atr.reindex(columns=s.columns).ffill().reindex(dates)
    frais = couts_bps / 1e4

    cash = capital
    lignes = []          # dict : ticker, sens (+1 / -1), qte, prix, extreme, atr, date, i
    derniere = {}        # (ticker, sens) -> indice de la dernière entrée
    trades, V, W, E = [], [], [], []

    def fermer(l, i, prix, motif):
        nonlocal cash, echange
        montant = l["qte"] * prix
        if l["sens"] > 0:
            cash += montant * (1 - frais)            # vente de l'achat
        else:
            cash -= montant * (1 + frais)            # rachat du short
        echange += montant
        trades.append({"ticker": l["ticker"], "sens": "achat" if l["sens"] > 0 else "short",
                       "date entrée": l["date"], "prix entrée": l["prix"],
                       "date sortie": dates[i], "prix sortie": prix, "motif": motif,
                       "séances": i - l["i"],
                       "performance": l["sens"] * (prix / l["prix"] - 1)})

    def niveau_stop(l):
        if stop_atr is not None and np.isfinite(l["atr"]):
            ecart = stop_atr * l["atr"]
        elif stop is not None:
            ecart = stop * (l["extreme"] if stop_suiveur else l["prix"])
        else:
            return None
        ref = l["extreme"] if stop_suiveur else l["prix"]
        return ref - ecart if l["sens"] > 0 else ref + ecart

    for i, d in enumerate(dates):
        prix_j = px.iloc[i]
        echange = 0.0
        if i > 0:                                                    # coût d'emprunt du jour
            cash -= sum(l["qte"] * prix_j[l["ticker"]] for l in lignes if l["sens"] < 0) \
                * emprunt / AN

        gardees = []                                                 # 1. stops
        for l in lignes:
            c = prix_j[l["ticker"]]
            niv = niveau_stop(l)
            touche = niv is not None and (c <= niv if l["sens"] > 0 else c >= niv)
            if touche:
                fermer(l, i, c, "stop")
            else:
                l["extreme"] = max(l["extreme"], c) if l["sens"] > 0 else min(l["extreme"], c)
                gardees.append(l)
        lignes = gardees

        gardees = []                                                 # 2. sorties sur signal
        for l in lignes:
            v = s.at[d, l["ticker"]]
            sortie = pd.notna(v) and (
                (l["sens"] > 0 and seuil_sortie is not None and v < seuil_sortie) or
                (l["sens"] < 0 and seuil_rachat is not None and v > seuil_rachat))
            if sortie:
                fermer(l, i, prix_j[l["ticker"]], "signal")
            else:
                gardees.append(l)
        lignes = gardees

        valeur = cash + sum(l["sens"] * l["qte"] * prix_j[l["ticker"]] for l in lignes)
        prev = s.loc[d].dropna()
        cand = [(t, +1, v) for t, v in prev[prev > seuil_achat].items()]
        if sens == "long_short":
            cand += [(t, -1, v) for t, v in prev[prev < seuil_short].items()]
        cand.sort(key=lambda x: -abs(x[2]))
        entrees = 0
        for t, sg, v in cand:                                        # 3. entrées
            if len(lignes) >= max_positions or entrees >= max_entrees_jour:
                break
            if sum(l["ticker"] == t and l["sens"] == sg for l in lignes) >= max_par_titre:
                continue
            if any(l["ticker"] == t and l["sens"] == -sg for l in lignes):
                continue                                             # pas d'achat et de short en même temps
            if (t, sg) in derniere and i - derniere[(t, sg)] < ecart_min:
                continue
            c = prix_j[t]
            if not np.isfinite(c) or c <= 0:
                continue
            part = 1 / max_positions
            if taille == "vol":
                vt = vol.at[d, t]
                if not np.isfinite(vt) or vt <= 0:
                    continue
                part *= min(vol_cible / vt, 1.0)
            engage = sum(l["qte"] * prix_j[l["ticker"]] for l in lignes)
            libre = max(valeur - engage, 0.0) / (1 + frais)
            montant = min(valeur * part, libre)
            qte = np.floor(montant / c) if titres_entiers else montant / c
            if qte <= 0 or qte * c < 0.01 * valeur * part:
                continue
            if sg > 0:
                cash -= qte * c * (1 + frais)
            else:
                cash += qte * c * (1 - frais)                        # produit de la vente à découvert
            echange += qte * c
            a = atr.at[d, t] if atr is not None else np.nan
            lignes.append({"ticker": t, "sens": sg, "qte": qte, "prix": c, "extreme": c,
                           "atr": a, "date": d, "i": i})
            derniere[(t, sg)] = i
            entrees += 1

        valeur = cash + sum(l["sens"] * l["qte"] * prix_j[l["ticker"]] for l in lignes)
        w = pd.Series(0.0, index=s.columns)
        for l in lignes:
            w[l["ticker"]] += l["sens"] * l["qte"] * prix_j[l["ticker"]] / valeur
        V.append(valeur); W.append(w); E.append(echange / valeur)

    V = pd.Series(V, index=dates)
    rendement = V.pct_change().iloc[1:]
    poids = pd.DataFrame(W, index=dates)
    echange = pd.Series(E, index=dates)

    c = close.loc[dates[0]:].ffill()
    presents = c.columns[c.iloc[0].notna()]
    v_b = (c[presents] / c[presents].iloc[0]).mean(axis=1)
    r_b = v_b.pct_change().reindex(rendement.index).fillna(0.0)

    for l in lignes:                                                 # lignes encore ouvertes
        fin = px.iloc[-1][l["ticker"]]
        trades.append({"ticker": l["ticker"], "sens": "achat" if l["sens"] > 0 else "short",
                       "date entrée": l["date"], "prix entrée": l["prix"],
                       "date sortie": pd.NaT, "prix sortie": fin, "motif": "ouverte",
                       "séances": len(dates) - 1 - l["i"],
                       "performance": l["sens"] * (fin / l["prix"] - 1)})
    regle = (f"poches (achat > {seuil_achat}, sortie < {seuil_sortie}"
             + (f", short < {seuil_short}, rachat > {seuil_rachat}" if sens == "long_short" else "")
             + (f", stop {stop_atr} ATR" if stop_atr is not None else f", stop {stop}") + ")")
    return {"poids": poids, "rendement": rendement, "benchmark": r_b, "echange": echange,
            "col": col, "regle": regle, "sens": sens,
            "trades": pd.DataFrame(trades), "valeur": V}


def resume_trades(S: dict) -> pd.DataFrame:
    """Statistiques des trades : nombre, % gagnants, gain moyen, durée, par sens et motif."""
    tr = S["trades"]
    if tr.empty:
        return pd.DataFrame()
    g = tr.groupby(["sens", "motif"])
    out = pd.DataFrame({
        "trades": g.size(),
        "% gagnants": g["performance"].apply(lambda x: (x > 0).mean() * 100).round(1),
        "perf moyenne (%)": (g["performance"].mean() * 100).round(2),
        "durée moyenne (séances)": g["séances"].mean().round(1),
    })
    return out
