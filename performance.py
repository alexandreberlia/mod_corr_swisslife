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
            elif any(k in i for k in ("CAGR", "Volatilité", "drawdown", "CVaR", "Hit rate",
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
# 5. Variante « lignes » : seuils, plusieurs lignes par titre, stop
# ---------------------------------------------------------------------------
def strategie_lignes(pred: pd.DataFrame, close: pd.DataFrame, col: str | None = None,
                     seuil_achat: float = 0.0, seuil_sortie: float | None = 0.0,
                     stop: float | None = 0.08, stop_suiveur: bool = False,
                     max_positions: int = 10, max_par_titre: int = 2, ecart_min: int = 3,
                     taille: str = "egale", vol_cible: float = 0.15, span_vol: int = 60,
                     capital: float = 100_000, couts_bps: float = 0.0,
                     titres_entiers: bool = False) -> dict:
    """Portefeuille long-only fait de LIGNES (comme votre ancien backtest).

    Chaque soir t, dans cet ordre, au cours de clôture de t :
      1. stop      : une ligne est vendue si le cours est tombé de `stop` (8 %) sous son prix
                     d'entrée ; avec stop_suiveur=True, sous le plus haut atteint depuis l'entrée.
                     None = pas de stop.
      2. sortie    : toutes les lignes d'un titre sont vendues si sa prévision < seuil_sortie.
                     None = pas de sortie sur signal (stop seul).
      3. achats    : une NOUVELLE ligne est ouverte si prévision > seuil_achat, que le titre a
                     moins de `max_par_titre` lignes, que la dernière entrée sur ce titre date
                     d'au moins `ecart_min` séances, et que le portefeuille a moins de
                     `max_positions` lignes. Les plus fortes prévisions passent en premier.
    Taille d'une ligne : "egale" -> valeur du portefeuille / max_positions
                         "vol"   -> idem x (vol_cible / vol du titre), plafonné à 1 part
    Les seuils sont en unités de la prévision (sigma si la cible est return_vol).
    Renvoie le même dictionnaire que strategie() (evaluer, pnl_par_annee, graphique
    fonctionnent tels quels) + 'trades', le journal des lignes.
    """
    col = col or next(c for c in pred.columns if c not in ("target", "y"))
    p = pred[col].copy()
    p.index = p.index.set_names(["date", "ticker"])
    s = p.unstack("ticker").sort_index()
    s.index = pd.to_datetime(s.index)
    dates = s.index
    close = close.reindex(columns=s.columns)
    px = close.ffill().reindex(dates)
    vol = (np.log(close).diff().ewm(span=span_vol, min_periods=20).std() * np.sqrt(AN)).reindex(dates)
    frais = couts_bps / 1e4

    cash = capital
    lignes = []                    # dict : ticker, qte, prix_entree, plus_haut, date_entree, i_entree
    derniere_entree = {}
    trades, V, W, E = [], [], [], []

    def vendre(l, i, prix, motif):
        nonlocal cash, echange
        montant = l["qte"] * prix
        cash += montant * (1 - frais)
        echange += montant
        trades.append({"ticker": l["ticker"], "date entrée": l["date"], "prix entrée": l["prix"],
                       "date sortie": dates[i], "prix sortie": prix, "motif": motif,
                       "séances": i - l["i"], "performance": prix / l["prix"] - 1})

    for i, d in enumerate(dates):
        prix_j = px.iloc[i]
        echange = 0.0
        gardees = []
        for l in lignes:                                              # 1. stops
            c = prix_j[l["ticker"]]
            l["haut"] = max(l["haut"], c)
            ref = l["haut"] if stop_suiveur else l["prix"]
            if stop is not None and c <= ref * (1 - stop):
                vendre(l, i, c, "stop")
            else:
                gardees.append(l)
        lignes = gardees
        if seuil_sortie is not None:                                  # 2. sortie sur signal
            gardees = []
            for l in lignes:
                v = s.at[d, l["ticker"]]
                if pd.notna(v) and v < seuil_sortie:
                    vendre(l, i, prix_j[l["ticker"]], "signal")
                else:
                    gardees.append(l)
            lignes = gardees

        valeur = cash + sum(l["qte"] * prix_j[l["ticker"]] for l in lignes)
        candidats = s.loc[d].dropna()
        candidats = candidats[candidats > seuil_achat].sort_values(ascending=False)
        for t, v in candidats.items():                                # 3. achats
            if len(lignes) >= max_positions:
                break
            if sum(l["ticker"] == t for l in lignes) >= max_par_titre:
                continue
            if t in derniere_entree and i - derniere_entree[t] < ecart_min:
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
            montant = min(valeur * part, cash / (1 + frais))
            qte = np.floor(montant / c) if titres_entiers else montant / c
            if qte <= 0 or qte * c < 0.01 * valeur * part:
                continue
            cash -= qte * c * (1 + frais)
            echange += qte * c
            lignes.append({"ticker": t, "qte": qte, "prix": c, "haut": c, "date": d, "i": i})
            derniere_entree[t] = i

        valeur = cash + sum(l["qte"] * prix_j[l["ticker"]] for l in lignes)
        w = pd.Series(0.0, index=s.columns)
        for l in lignes:
            w[l["ticker"]] += l["qte"] * prix_j[l["ticker"]] / valeur
        V.append(valeur); W.append(w); E.append(echange / valeur)

    V = pd.Series(V, index=dates)
    rendement = V.pct_change().iloc[1:]
    poids = pd.DataFrame(W, index=dates)
    echange = pd.Series(E, index=dates)

    c = close.loc[dates[0]:].ffill()
    presents = c.columns[c.iloc[0].notna()]
    v_b = (c[presents] / c[presents].iloc[0]).mean(axis=1)
    r_b = v_b.pct_change().reindex(rendement.index).fillna(0.0)

    for l in lignes:                                                  # lignes encore ouvertes
        trades.append({"ticker": l["ticker"], "date entrée": l["date"], "prix entrée": l["prix"],
                       "date sortie": pd.NaT, "prix sortie": px.iloc[-1][l["ticker"]],
                       "motif": "ouverte", "séances": len(dates) - 1 - l["i"],
                       "performance": px.iloc[-1][l["ticker"]] / l["prix"] - 1})
    return {"poids": poids, "rendement": rendement, "benchmark": r_b, "echange": echange,
            "col": col, "regle": f"lignes (achat > {seuil_achat}, sortie < {seuil_sortie}, "
                                 f"stop {stop})", "sens": "long_only",
            "trades": pd.DataFrame(trades), "valeur": V}
