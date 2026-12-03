"""
Test de la prévision de volatilité, à partir des seuls cours de clôture.
À coller APRÈS le bloc où `prices` est chargé (tableau dates x titres des clôtures).
Ne dépend ni de data_prep, ni du modèle.
"""
import numpy as np
import pandas as pd

H = 5                      # horizon de la prévision (le même que dans le modèle)
DEBUT_VAL = "2019-01-01"   # mêmes dates de découpage que dans le modèle
DEBUT_TEST = "2021-01-01"

# ---- 1. Les cours ---------------------------------------------------------
close = prices.copy()
if isinstance(close.columns, pd.MultiIndex):          # format yfinance (Close, titre)
    close = close["Close"]
close.index = pd.to_datetime(close.index)
close = close.sort_index().astype(float)

r = np.log(close).diff()
r = r.where(close.notna() & close.shift(1).notna())   # pas de rendement sur un trou
zeros = (r == 0).mean().mean()
print(f"Part des rendements exactement nuls : {zeros:.1%}  (au-dessus de 5 %, cours recopiés les jours fériés)")
r = r.mask(r == 0)                                     # on ignore ces jours recopiés

# ---- 2. Volatilités passées et future (annualisées, en log) --------------
def vol(n):
    v = np.sqrt((r ** 2).rolling(n, min_periods=max(3, int(0.8 * n))).mean() * 252)
    return np.log(v.clip(lower=0.01))                  # plancher 1 % : évite log(0)

passe = {"v5": vol(5), "v22": vol(22), "v66": vol(66)}
futur = vol(H).shift(-H)                               # vol des H séances SUIVANTES

def long(x, nom):
    s = x.stack(); s.index = s.index.set_names(["date", "ticker"]); return s.rename(nom)

L = pd.concat([long(futur, "y")] + [long(v, k) for k, v in passe.items()], axis=1).dropna()
d = L.index.get_level_values("date")
L["split"] = np.where(d < DEBUT_VAL, "train", np.where(d < DEBUT_TEST, "val", "test"))
print(f"\nCible y : moyenne {L['y'].mean():.2f} (attendu entre -1.8 et -1.2), "
      f"écart-type {L['y'].std():.2f}, lignes {len(L)}")

# ---- 3. Repères : persistance et HAR -------------------------------------
def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()

X = ["v5", "v22", "v66"]
tr = L[L["split"] == "train"]
A = np.column_stack([np.ones(len(tr))] + [tr[c] for c in X])
coef = np.linalg.lstsq(A, tr["y"].to_numpy(), rcond=None)[0]
L["har"] = coef[0] + L[X].to_numpy() @ coef[1:]
print("Coefficients HAR (constante, v5, v22, v66) :", np.round(coef, 2))

res = pd.DataFrame({s: {"persistance (v22)": r2(g["y"], g["v22"]),
                        "HAR": r2(g["y"], g["har"])}
                    for s, g in L.groupby("split")})[["train", "val", "test"]]
print("\nR² (attendu : 0.3 à 0.6, positifs partout)")
print(res.round(3).to_string())

# ---- 4. Le réseau sur les mêmes lignes (à lancer après l'entraînement) ---
p = predict(model, loaders["val"])
col = [c for c in p.columns if c not in ("target", "y")][0]
print(f"\nColonne de prévision utilisée : '{col}'")
p.index = p.index.set_names(["date", "ticker"])
p = p.rename(index=pd.Timestamp, level="date")
C = p[[col]].join(L[["y", "v22", "har"]], how="inner").dropna()
print(f"Lignes communes avec y : {len(C)} sur {len(p)}")
print(f"Prévision du réseau : moyenne {C[col].mean():.2f}, écart-type {C[col].std():.2f}")
print(f"Vraie vol future y  : moyenne {C['y'].mean():.2f}, écart-type {C['y'].std():.2f}")
print(f"Corrélation réseau / y : {C[col].corr(C['y']):.3f}   HAR / y : {C['har'].corr(C['y']):.3f}")
print(f"R² réseau {r2(C['y'], C[col]):.3f}   R² HAR {r2(C['y'], C['har']):.3f}   (mêmes lignes)")
