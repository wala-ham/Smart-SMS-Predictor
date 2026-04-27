# ============================================================
#  SMART SMS PREDICTOR — Training  (XGBoost + CV + LightGBM + RSF)
# ============================================================
import os, warnings
import numpy as np, pandas as pd, joblib
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing   import LabelEncoder
from sklearn.metrics         import classification_report, roc_auc_score
import xgboost  as xgb
import lightgbm as lgb
from sksurv.ensemble  import RandomSurvivalForest
from sksurv.metrics   import concordance_index_censored
from config import FEATURE_COLS, XGB_PARAMS, RSF_PARAMS, MODEL_DIR

def encode_categoricals(feat_df):
    le = LabelEncoder()
    feat_df = feat_df.copy()
    feat_df["smsc_encoded"] = le.fit_transform(feat_df["most_common_smsc"].astype(str))
    return feat_df, le

def get_X(feat_df): return feat_df[FEATURE_COLS].values

# ── XGBoost + 5-fold CV ──────────────────────────────────
def train_xgboost(feat_df):
    print("\n" + "="*55)
    print("  MODÈLE 1 — XGBoost + Cross-Validation 5-fold")
    print("="*55)
    X = get_X(feat_df); y = feat_df["last_delivered"].values
    X_tr,X_te,y_tr,y_te = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    spw = (y_tr==0).sum()/(y_tr==1).sum()
    print(f"  class 0:{(y_tr==0).sum():,}  class 1:{(y_tr==1).sum():,}  spw={spw:.2f}")
    model = xgb.XGBClassifier(**XGB_PARAMS, scale_pos_weight=spw)
    model.fit(X_tr, y_tr, eval_set=[(X_te,y_te)], verbose=100)
    y_prob = model.predict_proba(X_te)[:,1]
    print(f"\n  AUC-ROC (test)  : {roc_auc_score(y_te,y_prob):.4f}")
    print(classification_report(y_te,(y_prob>=0.5).astype(int),
          target_names=["Échec","Livré"],digits=3))
    print("  Cross-Validation 5-fold…")
    skf = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    scores = cross_val_score(xgb.XGBClassifier(**XGB_PARAMS,scale_pos_weight=spw),
                             X,y,cv=skf,scoring="roc_auc",n_jobs=-1)
    print(f"  CV folds : {[f'{s:.4f}' for s in scores]}")
    print(f"  CV mean  : {scores.mean():.4f} ± {scores.std():.4f}")
    fi = pd.Series(model.feature_importances_,index=FEATURE_COLS)
    print("\n  Top 5 features :")
    print(fi.sort_values(ascending=False).head(5).to_string())
    return model

# ── LightGBM comparison ──────────────────────────────────
def compare_lightgbm(feat_df):
    print("\n" + "─"*55)
    print("  BONUS — LightGBM (comparaison)")
    print("─"*55)
    X = get_X(feat_df); y = feat_df["last_delivered"].values
    X_tr,X_te,y_tr,y_te = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    m = lgb.LGBMClassifier(n_estimators=200,learning_rate=0.08,max_depth=6,
                            class_weight="balanced",random_state=42,n_jobs=-1,verbose=-1)
    m.fit(X_tr,y_tr)
    auc = roc_auc_score(y_te, m.predict_proba(X_te)[:,1])
    print(f"  LightGBM AUC : {auc:.4f}  (XGBoost reste le modèle principal)")
    return auc

# ── RSF ─────────────────────────────────────────────────
def train_rsf(feat_df):
    print("\n" + "="*55)
    print("  MODÈLE 2 — Random Survival Forest (7j / 30j)")
    print("="*55)
    X = get_X(feat_df)
    y = np.array([(bool(e),float(t)) for e,t in zip(feat_df["rsf_event"],feat_df["rsf_time"])],
                 dtype=[("event","?"),("time","<f8")])
    mask = y["time"]>0; X,y = X[mask],y[mask]
    X_tr,X_te,y_tr,y_te = train_test_split(X,y,test_size=0.2,random_state=42)
    print(f"  Events:{y_tr['event'].sum():,}  Censored:{(~y_tr['event']).sum():,}")
    rsf = RandomSurvivalForest(**RSF_PARAMS)
    rsf.fit(X_tr,y_tr)
    ci = concordance_index_censored(y_te["event"],y_te["time"],rsf.predict(X_te))[0]
    t_max = rsf.unique_times_.max()
    print(f"\n  C-index : {ci:.4f}  |  Window: 0j→{t_max:.0f}j")
    if t_max < 30: print(f"  ⚠️  P(30j) = extrapolation")
    return rsf

# ── Save/Load ────────────────────────────────────────────
def save_models(xgb_m,rsf_m,le):
    os.makedirs(MODEL_DIR,exist_ok=True)
    joblib.dump(xgb_m, os.path.join(MODEL_DIR,"xgboost.pkl"))
    joblib.dump(rsf_m, os.path.join(MODEL_DIR,"rsf.pkl"))
    joblib.dump(le,    os.path.join(MODEL_DIR,"label_encoder.pkl"))
    print(f"💾  Models → {MODEL_DIR}/")

def load_models():
    xm = joblib.load(os.path.join(MODEL_DIR,"xgboost.pkl"))
    rm = joblib.load(os.path.join(MODEL_DIR,"rsf.pkl"))
    le = joblib.load(os.path.join(MODEL_DIR,"label_encoder.pkl"))
    print("✔  Models loaded."); return xm,rm,le

def models_exist():
    return all(os.path.exists(os.path.join(MODEL_DIR,f))
               for f in ["xgboost.pkl","rsf.pkl","label_encoder.pkl"])

def run_training(feat_df):
    feat_df_enc,le = encode_categoricals(feat_df)
    xgb_m = train_xgboost(feat_df_enc)
    compare_lightgbm(feat_df_enc)
    rsf_m = train_rsf(feat_df_enc)
    save_models(xgb_m,rsf_m,le)
    return xgb_m,rsf_m,le
