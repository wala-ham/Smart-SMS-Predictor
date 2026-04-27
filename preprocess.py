# ============================================================
#  SMART SMS PREDICTOR — Preprocessing & Feature Engineering
# ============================================================
import json, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from config import VALID_STATUS, SUCCESS_STATUS

KEEP = {"msisdn","status","status_last_updated_at","campagne_id",
        "country_code","encoding","message_lenth","message_length",
        "smsc_name","first_name","last_name"}

def load_ndjson(path):
    print(f"\n📂  Chargement : {path}")
    records = []
    with open(path,"r",encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    obj = json.loads(line)
                    records.append({k: obj.get(k) for k in KEEP})
                except: pass
    df = pd.DataFrame(records)
    print(f"    ✔  {len(df):,} enregistrements chargés")
    return df

def _parse_date(val):
    if isinstance(val,dict) and "$date" in val:
        return pd.to_datetime(val["$date"],utc=True,errors="coerce")
    return pd.to_datetime(val,utc=True,errors="coerce")

def clean_data(df):
    print("\n🧹  Nettoyage…")
    print(f"    Avant  : {len(df):,}")
    df = df[df["status"].isin(VALID_STATUS)].copy()
    print(f"    Après filtre statuts : {len(df):,}")
    df["is_delivered"] = (df["status"] == SUCCESS_STATUS).astype(int)
    df["date"]    = df["status_last_updated_at"].apply(_parse_date)
    df = df.dropna(subset=["date"])
    df["msg_len"] = (df.get("message_lenth",pd.Series(dtype=float))
                     .combine_first(df.get("message_length",pd.Series(dtype=float)))
                     .fillna(0).astype(int))
    df["is_utf16"]    = (df["encoding"].fillna("GSM_7BIT").str.upper()=="UTF16").astype(int)
    df["country_code"] = df["country_code"].fillna("0").astype(str).str.strip()
    df["smsc_name"]    = df["smsc_name"].fillna("unknown").astype(str)
    df["campagne_id"]  = pd.to_numeric(df["campagne_id"],errors="coerce").fillna(0).astype(int)
    df["first_name"]   = df["first_name"].fillna("").astype(str).str.strip()
    df["last_name"]    = df["last_name"].fillna("").astype(str).str.strip()
    print(f"    Final  : {len(df):,}  |  Tx livraison: {df['is_delivered'].mean()*100:.1f}%")
    return df

def build_contact_features(df):
    print("\n⚙️   Feature engineering par contact…")
    df = df.sort_values(["msisdn","date"])
    rows = []
    for msisdn, grp in df.groupby("msisdn", sort=False):
        grp = grp.sort_values("date")
        statuses = grp["is_delivered"].tolist()
        n = len(statuses)
        hist = statuses[:-1] if n>1 else statuses
        delivery_rate_excl = sum(hist)/len(hist) if hist else statuses[0]
        delivery_rate_full = sum(statuses)/n
        last_3_rate = np.mean(hist[-3:]) if len(hist)>=3 else np.mean(hist)
        last_5_rate = np.mean(hist[-5:]) if len(hist)>=5 else np.mean(hist)
        consecutive_failures = 0
        for s in reversed(statuses):
            if s==0: consecutive_failures+=1
            else: break
        last_delivered = statuses[-1]
        first_date = grp["date"].iloc[0]; last_date = grp["date"].iloc[-1]
        duration = max((last_date-first_date).total_seconds()/86400, 0.5)
        n_campaigns = grp["campagne_id"].nunique()
        cc = grp["country_code"].iloc[0]
        is_local = int(str(cc).strip()=="216")
        utf16_rate = grp["is_utf16"].mean()
        avg_msg_len = grp["msg_len"].mean()
        smsc_most = grp["smsc_name"].mode().iloc[0]
        # Nom / Prénom — première valeur non vide
        fn = next((v for v in grp["first_name"] if v), "")
        ln = next((v for v in grp["last_name"]  if v), "")
        rows.append(dict(
            msisdn=msisdn, first_name=fn, last_name=ln,
            total_sends=n, delivery_rate_excl_last=delivery_rate_excl,
            delivery_rate_full=delivery_rate_full,
            last_3_rate=last_3_rate, last_5_rate=last_5_rate,
            consecutive_failures=consecutive_failures,
            last_delivered=last_delivered, n_campaigns=n_campaigns,
            is_local=is_local, country_code=cc,
            utf16_rate=utf16_rate, avg_msg_len=avg_msg_len,
            most_common_smsc=smsc_most, duration_days=duration,
            first_date=first_date, last_date=last_date,
            rsf_event=bool(last_delivered==0), rsf_time=max(duration,0.5),
        ))
    feat_df = pd.DataFrame(rows)
    print(f"    ✔  {len(feat_df):,} contacts uniques")
    return feat_df

def prepare_dataset(path):
    raw   = load_ndjson(path)
    clean = clean_data(raw)
    return build_contact_features(clean)
