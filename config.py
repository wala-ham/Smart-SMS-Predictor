# ============================================================
#  SMART SMS PREDICTOR — Config
# ============================================================

DATA_PATH   = "user_contact.json"
MODEL_DIR   = "./models"

# Status codes (from EasyBulk guide)
SUCCESS_STATUS  = 1              # Livré ✅
FAILURE_STATUS  = [2, 4, 8]     # Non envoyé / En cours / À traiter
VALID_STATUS    = [1, 2, 4, 8]  # Keep only these → delete the rest

# ---- Thresholds ----
XGB_THRESHOLD   = 0.50   # XGBoost : score min pour "inclure" un contact
RSF_THRESHOLD_7 = 0.40   # RSF : proba min de survie à 7 jours
RSF_THRESHOLD_30= 0.30   # RSF : proba min de survie à 30 jours

# ---- XGBoost hyper-params ----
XGB_PARAMS = dict(
    n_estimators   = 300,
    max_depth      = 6,
    learning_rate  = 0.08,
    subsample      = 0.8,
    colsample_bytree = 0.8,
    eval_metric    = "auc",
    random_state   = 42,
    n_jobs         = -1,
)

# ---- RSF hyper-params ----
RSF_PARAMS = dict(
    n_estimators      = 30,
    min_samples_split = 50,
    min_samples_leaf  = 100,
    max_depth         = 5,
    max_features      = "sqrt",
    max_samples       = 0.3,
    n_jobs            = -1,
    random_state      = 42,
)

# Features used by both models
FEATURE_COLS = [
    "total_sends",
    "delivery_rate_excl_last",   # rate WITHOUT last message (no leakage)
    "last_3_rate",
    "last_5_rate",
    "consecutive_failures",
    "n_campaigns",
    "is_local",
    "utf16_rate",
    "avg_msg_len",
    "smsc_encoded",
]
