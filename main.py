#!/usr/bin/env python3
# ============================================================
#  SMART SMS PREDICTOR — Main
#
#  Usage :
#    python main.py            → entraîne + prédit
#    python main.py --predict  → utilise modèles sauvegardés
#    python main.py --top 100  → affiche les 100 premiers contacts
# ============================================================
import sys
import time
import argparse
import warnings
warnings.filterwarnings("ignore")

from config     import DATA_PATH
from preprocess import prepare_dataset
from train      import run_training, load_models, models_exist
from predict    import run_predictions


def main():
    parser = argparse.ArgumentParser(description="Smart SMS Predictor")
    parser.add_argument("--predict", action="store_true",
                        help="Charge les modèles existants (sans ré-entraîner)")
    parser.add_argument("--top",     type=int, default=50,
                        help="Nombre de contacts à afficher (défaut: 50)")
    parser.add_argument("--data",    type=str, default=DATA_PATH,
                        help="Chemin vers le fichier JSON")
    args = parser.parse_args()

    print("\n" + "╔" + "═"*53 + "╗")
    print("║    🚀  SMART SMS PREDICTOR — EasyBulk Optimizer    ║")
    print("╚" + "═"*53 + "╝")
    print(f"  2 modèles : XGBoost (classification) + RSF (survie)")
    print(f"  Prédictions à : 7 jours  |  30 jours\n")

    t0 = time.time()

    # ── Étape 1 : Données ──────────────────────────────────
    feat_df = prepare_dataset(args.data)

    # ── Étape 2 : Modèles ──────────────────────────────────
    if args.predict and models_exist():
        print("\n⚡  Mode rapide : chargement des modèles sauvegardés…")
        xgb_model, rsf_model, le = load_models()
        # Re-encoder l'opérateur avec le même LabelEncoder
        known   = set(le.classes_)
        feat_df["most_common_smsc"] = feat_df["most_common_smsc"].apply(
            lambda x: x if x in known else le.classes_[0]
        )
        feat_df["smsc_encoded"] = le.transform(
            feat_df["most_common_smsc"].astype(str)
        )
    else:
        print("\n🏋️   Entraînement des modèles…")
        xgb_model, rsf_model, le = run_training(feat_df)

    # ── Étape 3 : Prédictions & Affichage ──────────────────
    results = run_predictions(feat_df, xgb_model, rsf_model, le, top_n=args.top)

    # Sauvegarder pour l'API
    import joblib
    import os
    joblib.dump(results, os.path.join("models", "results_cache.pkl"))
    print("💾  Cache résultats → models/results_cache.pkl")

    # ── Sauvegarde CSV ─────────────────────────────────────
    out_path = "resultats_contacts.csv"
    results.to_csv(out_path, index=False)
    print(f"\n📄  Résultats complets → {out_path}")
    print(f"⏱️   Temps total : {time.time()-t0:.1f}s")
    print()


if __name__ == "__main__":
    main()
