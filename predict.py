# ============================================================
#  SMART SMS PREDICTOR — Prédictions & Affichage
#
#  Décision 3 classes :
#    🟢 Available  → xgb_score >= 0.65
#    🟡 Suspected  → 0.30 <= xgb_score < 0.65
#    🔴 NA         → xgb_score < 0.30
#
#  Probabilités affichées :
#    P_Available   = xgb_score (confiance joignable)
#    P_Suspect     = incertitude = 1 - |2p-1|  (max à p=0.5)
#    P_NA_XGB      = 1 - xgb_score (risque échec XGBoost)
#    P_NA_RSF_7j   = 1 - rsf_7j   (risque inactif dans 7 jours)
#    P_NA_RSF_30j  = 1 - rsf_30j  (risque inactif dans 30 jours)
# ============================================================
import warnings, numpy as np, pandas as pd
from tabulate import tabulate
warnings.filterwarnings("ignore")
from sklearn.preprocessing import LabelEncoder
from config import FEATURE_COLS, XGB_THRESHOLD, RSF_THRESHOLD_7

AVAIL_THRESHOLD   = 0.65
SUSPECT_THRESHOLD = 0.3

# ── XGBoost score ─────────────────────────────
def predict_xgboost(feat_df, xgb_model):
    return xgb_model.predict_proba(feat_df[FEATURE_COLS].values)[:,1]

# ── RSF survival ──────────────────────────────
def predict_survival(feat_df, rsf_model, mean_obs_days=5.5):
    """Prédiction RSF en batches pour éviter l'erreur mémoire."""
    X = feat_df[FEATURE_COLS].values
    BATCH = 2000          # ← ajuste si besoin (1000 si ça replante)
    H_list = []

    for i in range(0, len(X), BATCH):
        batch = X[i:i+BATCH]
        H_list.append(rsf_model.predict(batch))

    H = np.concatenate(H_list)
    H_norm = (H - H.min()) / (H.max() - H.min() + 1e-9)
    mean_obs = feat_df["duration_days"].mean()
    prob_7  = np.exp(-H_norm * (7.0  / mean_obs))
    prob_30 = np.exp(-H_norm * (30.0 / mean_obs))
    return prob_7, prob_30

# ── 3-class decision ──────────────────────────
# Ajouter dans predict.py, dans la fonction decision_3class
def decision_3class(xgb_score, total_sends):
    if total_sends < 3:
        return "Suspected"          # ← pas assez d'historique → doute
    if xgb_score >= AVAIL_THRESHOLD:
        return "Available"
    elif xgb_score >= SUSPECT_THRESHOLD:
        return "Suspected"
    else:
        return "NA"                 

# ── Full recommendations ──────────────────────
def make_recommendations(feat_df, xgb_model, rsf_model, le):
    feat_df = feat_df.copy()
    known = set(le.classes_)
    feat_df["most_common_smsc"] = feat_df["most_common_smsc"].apply(
        lambda x: x if x in known else le.classes_[0])
    feat_df["smsc_encoded"] = le.transform(feat_df["most_common_smsc"].astype(str))

    result = feat_df[["msisdn","first_name","last_name","total_sends",
                       "delivery_rate_full","consecutive_failures",
                       "last_delivered","n_campaigns","duration_days"]].copy()

    # Modèle 1 — XGBoost
    p = predict_xgboost(feat_df, xgb_model)
    result["xgb_score"] = p

    # Modèle 2 — RSF
    mean_obs = feat_df["duration_days"].mean()
    p7, p30  = predict_survival(feat_df, rsf_model, mean_obs)
    result["rsf_7j"]  = p7
    result["rsf_30j"] = p30

    # Décision 3 classes
    result["decision"] = result.apply(
        lambda r: decision_3class(r["xgb_score"], r["total_sends"]), axis=1
    )   

    # Probabilités détaillées
    result["p_available"]  = (p * 100).round(1)
    result["p_suspect"]    = ((1 - np.abs(2*p - 1)) * 100).round(1)  # max à p=0.5
    result["p_na_xgb"]     = ((1 - p) * 100).round(1)
    result["p_na_rsf_7j"]  = ((1 - p7) * 100).round(1)
    result["p_na_rsf_30j"] = ((1 - p30) * 100).round(1)

    # Score global 0-100 (barre de progression)
    result["score"] = (p * 100).round(0).astype(int)

    return result.sort_values("xgb_score", ascending=False).reset_index(drop=True)

# ── Terminal display ──────────────────────────
def display_results(result, top_n=30):
    print("\n" + "="*80)
    print(f"  📋  CONTACTS — Top {top_n}  (décision 3 classes)")
    print("="*80)
    d = result.head(top_n).copy()
    d["Téléphone"]   = d["msisdn"].apply(lambda s: str(s)[:4]+"X"*(len(str(s))-6)+str(s)[-2:])
    d["Prénom/Nom"]  = (d["first_name"].str.title() + " " + d["last_name"].str.title()).str.strip()
    d["Décision"]    = d["decision"].map({"Available":"🟢 Available","Suspected":"🟡 Suspected","NA":"🔴 NA"})
    d["Score"]       = d["score"].map(lambda v: f"{'█'*int(v/10):<10} {v}%")
    d["P_Avail"]     = d["p_available"].map("{:.0f}%".format)
    d["P_Susp"]      = d["p_suspect"].map("{:.0f}%".format)
    d["P_NA_XGB"]    = d["p_na_xgb"].map("{:.0f}%".format)
    d["P_NA_7j"]     = d["p_na_rsf_7j"].map("{:.0f}%".format)
    d["P_NA_30j"]    = d["p_na_rsf_30j"].map("{:.0f}%".format)
    print(tabulate(d[["Prénom/Nom","Téléphone","Décision","Score",
                       "P_Avail","P_Susp","P_NA_XGB","P_NA_7j","P_NA_30j"]],
                   headers="keys", tablefmt="rounded_outline", showindex=False))

def display_summary(result):
    n  = len(result)
    vc = result["decision"].value_counts()
    na = vc.get("NA",0); su = vc.get("Suspected",0); av = vc.get("Available",0)
    print("\n"+"╔"+"═"*52+"╗")
    print("║          📊  RÉSUMÉ EXÉCUTIF                     ║")
    print("╚"+"═"*52+"╝")
    print(f"  Total contacts       : {n:>8,}")
    print(f"  🟢 Available         : {av:>8,}  ({av/n*100:.1f}%)")
    print(f"  🟡 Suspected         : {su:>8,}  ({su/n*100:.1f}%)")
    print(f"  🔴 NA                : {na:>8,}  ({na/n*100:.1f}%)")
    print(f"  💰 Budget économisé  : {(na+su)/n*100:.1f}%  (excl. NA+Suspected)")
    print("═"*54)

def run_predictions(feat_df, xgb_model, rsf_model, le, top_n=30):
    print("\n⚡  Calcul des scores…")
    result = make_recommendations(feat_df, xgb_model, rsf_model, le)
    display_summary(result)
    display_results(result, top_n=top_n)
    return result
