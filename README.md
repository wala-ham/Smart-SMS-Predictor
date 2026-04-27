# Smart SMS Predictor v2 — EasyBulk Optimizer

## Colonnes du Dashboard

| Colonne | Source | Description |
|---------|--------|-------------|
| Contact | DB | Nom + Prénom + Téléphone masqué |
| Score | XGBoost | Barre 0-100, confiance globale |
| Décision IA | XGBoost | 🟢 Available / 🟡 Suspected / 🔴 NA |
| P_Available | XGBoost | % confiance joignable |
| P_Suspect | XGBoost | % incertitude (max à 50%) |
| P_NA XGB | XGBoost | % risque échec modèle principal |
| P_NA RSF 7j | RSF | % risque inactif dans 7 jours |
| P_NA RSF 30j | RSF | % risque inactif dans 30 jours |

## Lancement
```bash
venv\Scripts\activate
pip install -r requirements.txt
python main.py        # entraîner
python api.py         # http://localhost:5000
```
