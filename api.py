#!/usr/bin/env python3
# ============================================================
#  SMART SMS PREDICTOR — Flask API
# ============================================================
import os, sys, warnings, io
import pandas as pd
from flask import Flask, jsonify, request, send_file, send_from_directory
from flask_cors import CORS
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

from config     import DATA_PATH, MODEL_DIR
from train      import load_models, models_exist
from preprocess import prepare_dataset
from predict    import make_recommendations

app  = Flask(__name__, static_folder="static")
CORS(app)

print("🚀  Démarrage Smart SMS Predictor API…")
if not models_exist():
    print("❌  Lancez d'abord : python main.py")
    xgb_model = rsf_model = le = None
    results_df = pd.DataFrame()
else:
    xgb_model, rsf_model, le = load_models()
    print("⚙️   Chargement des features…")
    feat_df    = prepare_dataset(DATA_PATH)
    results_df = make_recommendations(feat_df, xgb_model, rsf_model, le)
    print(f"✅  {len(results_df):,} contacts prêts\n")


def to_record(row):
    fn = str(row.get("first_name","")).strip()
    ln = str(row.get("last_name", "")).strip()
    return {
        "msisdn":        str(row["msisdn"]),
        "first_name":    fn,
        "last_name":     ln,
        "full_name":     f"{fn} {ln}".strip() or "—",
        "total_sends":   int(row["total_sends"]),
        "delivery_rate": round(float(row["delivery_rate_full"])*100, 1),
        "score":         int(row["score"]),
        "decision":      str(row["decision"]),          # Available / Suspected / NA
        "p_available":   round(float(row["p_available"]),  1),
        "p_suspect":     round(float(row["p_suspect"]),    1),
        "p_na_xgb":      round(float(row["p_na_xgb"]),    1),
        "p_na_rsf_7j":   round(float(row["p_na_rsf_7j"]), 1),
        "p_na_rsf_30j":  round(float(row["p_na_rsf_30j"]),1),
    }


@app.route("/")
def index():
    return send_from_directory("static","index.html")

@app.route("/api/health")
def health():
    return jsonify({"status":"ok","models_loaded":xgb_model is not None,
                    "contacts_total":len(results_df)})

@app.route("/api/summary")
def summary():
    if results_df.empty: return jsonify({"error":"Modèles non chargés"}),503
    n  = len(results_df)
    vc = results_df["decision"].value_counts().to_dict()
    av = vc.get("Available",0); su = vc.get("Suspected",0); na = vc.get("NA",0)
    return jsonify({
        "total": n,
        "available":  av, "pct_available":  round(av/n*100,1),
        "suspected":  su, "pct_suspected":  round(su/n*100,1),
        "na":         na, "pct_na":         round(na/n*100,1),
        "budget_saved_pct": round((na+su)/n*100,1),
        "avg_score_available": round(float(results_df[results_df["decision"]=="Available"]["score"].mean()),1),
        "avg_score_na":        round(float(results_df[results_df["decision"]=="NA"]["score"].mean()),1),
    })

@app.route("/api/contacts")
def contacts():
    if results_df.empty: return jsonify({"error":"Modèles non chargés"}),503
    page     = int(request.args.get("page",1))
    per_page = int(request.args.get("per_page",50))
    dec_f    = request.args.get("decision","")
    q        = request.args.get("q","")
    df = results_df.copy()
    if dec_f:   df = df[df["decision"]==dec_f]
    if q:       df = df[df["msisdn"].astype(str).str.contains(q) |
                        df["first_name"].str.contains(q,case=False,na=False) |
                        df["last_name"].str.contains(q,case=False,na=False)]
    total  = len(df)
    start  = (page-1)*per_page
    page_df= df.iloc[start:start+per_page]
    return jsonify({"contacts":[to_record(r) for _,r in page_df.iterrows()],
                    "total":total,"page":page,"per_page":per_page,
                    "pages":(total+per_page-1)//per_page})

@app.route("/api/contacts/export")
def export_csv():
    if results_df.empty: return jsonify({"error":"Modèles non chargés"}),503
    dec_f = request.args.get("decision","")
    df = results_df[results_df["decision"]==dec_f] if dec_f else results_df.copy()
    buf = io.BytesIO(); df.to_csv(buf,index=False); buf.seek(0)
    return send_file(buf,mimetype="text/csv",as_attachment=True,
                     download_name="contacts_scores.csv")

@app.route("/api/predict",methods=["POST"])
def predict_numbers():
    if xgb_model is None: return jsonify({"error":"Modèles non chargés"}),503
    data = request.get_json() or {}
    msisdns = data.get("msisdns",[])
    if not msisdns: return jsonify({"error":"Champ msisdns manquant"}),400
    found   = results_df[results_df["msisdn"].astype(str).isin([str(m) for m in msisdns])]
    unknown = [m for m in msisdns if str(m) not in results_df["msisdn"].astype(str).values]
    results = [to_record(r) for _,r in found.iterrows()]
    for m in unknown:
        results.append({"msisdn":str(m),"first_name":"","last_name":"","full_name":"—",
                        "total_sends":0,"delivery_rate":None,"score":50,
                        "decision":"Suspected","p_available":50,"p_suspect":100,
                        "p_na_xgb":50,"p_na_rsf_7j":50,"p_na_rsf_30j":60,
                        "note":"Aucun historique"})
    return jsonify({"results":results,"total":len(results)})

@app.route("/api/predict/features", methods=["POST"])
def predict_features():
    import numpy as np
    from predict import decision_3class
    if xgb_model is None:
        return jsonify({"error": "Modeles non charges"}), 503
    data = request.get_json() or {}
    contacts = data.get("contacts", [])
    if not contacts:
        return jsonify({"error": "contacts manquant"}), 400
    results = []
    for c in contacts:
        total     = max(int(c.get("total_sends", 1)), 1)
        n_del     = int(c.get("n_delivered", 0))
        last3_del = int(c.get("last_3_delivered", 0))
        last5_del = int(c.get("last_5_delivered", 0))
        cons_fail = int(c.get("consecutive_failures", 0))
        n_camp    = max(int(c.get("n_campaigns", 1)), 1)
        is_local  = int(c.get("is_local", 1))
        utf16     = float(c.get("utf16_rate", 0.0))
        msg_len   = float(c.get("avg_msg_len", 120))
        smsc_name = str(c.get("smsc_name", "Orange"))
        dr_excl   = n_del / total
        l3        = last3_del / 3.0
        l5        = last5_del / 5.0
        known     = set(le.classes_)
        smsc_val  = smsc_name if smsc_name in known else le.classes_[0]
        smsc_enc  = int(le.transform([smsc_val])[0])
        feat_row  = np.array([[total, dr_excl, l3, l5, cons_fail,
                               n_camp, is_local, utf16, msg_len, smsc_enc]], dtype=float)
        xgb_score = float(xgb_model.predict_proba(feat_row)[0][1])
        score     = int(round(xgb_score * 100))
        decision  = decision_3class(xgb_score, total)
        try:
            H      = float(rsf_model.predict(feat_row)[0])
            H_norm = min(max(H / 10.0, 0.0), 1.0)
            p7     = float(np.exp(-H_norm * (7.0  / 5.5)))
            p30    = float(np.exp(-H_norm * (30.0 / 5.5)))
        except Exception:
            p7, p30 = 0.5, 0.5
        results.append({
            "label":        c.get("label", f"Contact {len(results)+1}"),
            "score":        score,
            "decision":     decision,
            "p_available":  round(xgb_score * 100, 1),
            "p_suspect":    round((1 - abs(2*xgb_score - 1)) * 100, 1),
            "p_na_xgb":     round((1 - xgb_score) * 100, 1),
            "p_na_rsf_7j":  round((1 - p7)  * 100, 1),
            "p_na_rsf_30j": round((1 - p30) * 100, 1),
            "features_used": {
                "total_sends":     total,
                "delivery_rate":   round(dr_excl * 100, 1),
                "last_3_rate":     round(l3 * 100, 1),
                "last_5_rate":     round(l5 * 100, 1),
                "consec_failures": cons_fail,
                "n_campaigns":     n_camp,
                "smsc":            smsc_name,
            }
        })
    return jsonify({"results": results, "total": len(results)})

@app.route("/api/contacts/add", methods=["POST"])
def add_to_base():
    import json as json_lib
    from datetime import datetime, timedelta

    data     = request.get_json() or {}
    contacts = data.get("contacts", [])
    if not contacts:
        return jsonify({"error": "contacts manquant"}), 400

    lines_written = 0
    base_date     = datetime.now()

    with open(DATA_PATH, "a", encoding="utf-8") as f:
        for c in contacts:
            total     = max(int(c.get("total_sends", 1)), 1)
            n_del     = int(c.get("n_delivered", 0))
            n_fail    = total - n_del
            smsc      = c.get("smsc_name", "Orange")
            label     = c.get("label", "Inconnu")
            parts     = label.strip().split(" ", 1)
            fn        = parts[0]
            ln        = parts[1] if len(parts) > 1 else ""
            msisdn    = c.get("msisdn", f"2169990{lines_written:04d}")
            utf16     = float(c.get("utf16_rate", 0))
            msg_len   = int(c.get("avg_msg_len", 120))

            # Reconstituer les SMS bruts
            statuses = [1] * n_del + [2] * n_fail
            for i, status in enumerate(statuses):
                dt = base_date - timedelta(days=(total - i) * 2)
                record = {
                    "msisdn":                 msisdn,
                    "first_name":             fn,
                    "last_name":              ln,
                    "status":                 status,
                    "status_last_updated_at": dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "campagne_id":            i + 1,
                    "country_code":           "216" if c.get("is_local", 1) else "33",
                    "encoding":               "UTF16" if utf16 > 0.5 else "GSM_7BIT",
                    "smsc_name":              smsc,
                    "message_lenth":          msg_len,
                }
                f.write(json_lib.dumps(record, ensure_ascii=False) + "\n")
                lines_written += 1

    return jsonify({
        "message": f"{len(contacts)} contact(s) ajouté(s) à la base",
        "lines_written": lines_written,
        "note": "Relancez python main.py pour ré-entraîner le modèle"
    })

if __name__ == "__main__":
    print([str(rule) for rule in app.url_map.iter_rules()])
    os.makedirs("static",exist_ok=True)
    print("🌐  http://localhost:5000")
    app.run(debug=True,host="0.0.0.0",port=5000)


