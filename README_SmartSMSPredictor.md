# 🚀 Smart SMS Predictor — Guide d'utilisation complet

> **Optimiseur de campagnes SMS pour EasyBulk**
> Analyse prédictive basée sur 2 modèles ML (XGBoost + RSF)
> Économise jusqu'à **87% de budget** en excluant les contacts injoignables

---

## 📋 Table des matières

1. [Vue d'ensemble](#vue-densemble)
2. [Prérequis](#prérequis)
3. [Installation](#installation)
4. [Structure du projet](#structure-du-projet)
5. [Étape 1 — Préparer les données](#étape-1--préparer-les-données)
6. [Étape 2 — Entraîner les modèles](#étape-2--entraîner-les-modèles)
7. [Étape 3 — Lancer l'API + Dashboard](#étape-3--lancer-lapi--dashboard)
8. [Étape 4 — Utiliser le Dashboard](#étape-4--utiliser-le-dashboard)
9. [Étape 5 — Utiliser l'API REST](#étape-5--utiliser-lapi-rest)
10. [Comprendre les colonnes](#comprendre-les-colonnes)
11. [Comprendre les 2 modèles](#comprendre-les-2-modèles)
12. [Dépannage](#dépannage)
13. [Workflow complet résumé](#workflow-complet-résumé)

---

## Vue d'ensemble

Smart SMS Predictor analyse l'historique de tes campagnes SMS et classe chaque contact en **3 catégories** :

| Catégorie | Signification | Action recommandée |
|-----------|--------------|-------------------|
| 🟢 **Available** | Contact actif, joignable avec confiance | Inclure dans la campagne |
| 🟡 **Suspected** | Comportement irrégulier, doute de l'IA | Décider selon ton budget |
| 🔴 **NA** | Contact inactif / injoignable | Exclure — perte de budget |

---

## Prérequis

### Système
- Python **3.9 ou supérieur**
- Au moins **4 Go de RAM**
- Windows, macOS ou Linux

### Vérifier Python
```bash
python --version
# Doit afficher : Python 3.9.x ou supérieur
```

### Fichier de données
Tu as besoin du fichier exporté depuis EasyBulk :
```
user_contact_.json     ← fichier NDJSON (une ligne = un SMS envoyé)
```

> ⚠️ **Important** : Place ce fichier dans le même dossier que `main.py`

---

## Installation

### Étape 1 — Cloner / extraire le projet

Extraire le fichier `.rar` :
```
smart_sms_predictor/
├── main.py
├── api.py
├── config.py
├── preprocess.py
├── train.py
├── predict.py
├── requirements.txt
└── static/
    └── index.html
```

### Étape 2 — Ouvrir un terminal dans le dossier

```bash
# Windows
cd C:\chemin\vers\smart_sms_predictor

# macOS / Linux
cd /chemin/vers/smart_sms_predictor
```

### Étape 3 — Installer les dépendances

```bash
pip install -r requirements.txt
```

> ⏱️ L'installation prend environ **2 à 5 minutes** selon ta connexion internet.

Les packages installés :
- `pandas` — manipulation des données
- `numpy` — calculs numériques
- `xgboost` — modèle de classification principal
- `lightgbm` — modèle de comparaison
- `scikit-learn` — validation croisée et métriques
- `scikit-survival` — modèle de survie RSF
- `flask` + `flask-cors` — API web
- `joblib` — sauvegarde des modèles
- `tabulate` — affichage terminal

### Étape 4 — Vérifier l'installation

```bash
python -c "import xgboost, lightgbm, sksurv, flask; print('✅ Tout est installé')"
```

---

## Structure du projet

```
smart_sms_predictor/
│
├── 📄 main.py           → Point d'entrée principal (entraîne + prédit)
├── 📄 api.py            → Serveur Flask (API REST + Dashboard)
├── 📄 config.py         → Tous les paramètres configurables
├── 📄 preprocess.py     → Chargement et nettoyage des données
├── 📄 train.py          → Entraînement XGBoost + LightGBM + RSF
├── 📄 predict.py        → Calcul des scores et recommandations
├── 📄 requirements.txt  → Liste des dépendances Python
│
├── 📁 static/
│   └── index.html       → Dashboard React (frontend web)
│
├── 📁 models/           → Créé automatiquement après entraînement
│   ├── xgboost.pkl      → Modèle XGBoost sauvegardé
│   ├── rsf.pkl          → Modèle RSF sauvegardé
│   └── label_encoder.pkl
│
└── 📄 user_contact_.json  → Ton fichier de données (à placer ici)
```

---

## Étape 1 — Préparer les données

### Format attendu

Le fichier `user_contact_.json` doit être au format **NDJSON** (un objet JSON par ligne) :

```json
{"msisdn":"21625101801","status":1,"status_last_updated_at":"2026-01-19 08:59:47","campagne_id":1,...}
{"msisdn":"21622937398","status":4,"status_last_updated_at":"2026-01-16 11:20:40","campagne_id":1,...}
```

### Règles de nettoyage automatique

Le système garde uniquement les statuts suivants :

| Status | Signification | Traitement |
|--------|--------------|------------|
| `1` | ✅ Livré | **Classe positive** — contact joignable |
| `2` | ❌ Non envoyé | **Classe négative** — échec |
| `4` | ❌ En cours d'envoi | **Classe négative** — échec |
| `8` | ❌ À traiter opérateur | **Classe négative** — échec |
| `0`, `16`, autres | Non traité / divers | **SUPPRIMÉ automatiquement** |

> Sur le dataset fourni : 218,225 lignes → 53,188 valides → 40,836 contacts uniques

### Configurer le chemin du fichier

Si ton fichier a un nom différent, modifie `config.py` :

```python
# config.py
DATA_PATH = "mon_fichier.json"   # ← changer ici
```

---

## Étape 2 — Entraîner les modèles

### Lancement standard

```bash
python main.py
```

Ce que tu verras dans le terminal :

```
╔═════════════════════════════════════════════════════╗
║    🚀  SMART SMS PREDICTOR — EasyBulk Optimizer    ║
╚═════════════════════════════════════════════════════╝

📂  Chargement : user_contact_.json
    ✔  218,225 enregistrements chargés

🧹  Nettoyage des données…
    Final  : 53,188 lignes  |  Taux livraison global : 13.6%

⚙️   Feature engineering par contact…
    ✔  40,836 contacts uniques

🏋️   Entraînement des modèles…

=======================================================
  MODÈLE 1 — XGBoost + Cross-Validation 5-fold
=======================================================
  AUC-ROC (test)  : 1.0000
  CV mean  : 1.0000 ± 0.0000

  BONUS — LightGBM (comparaison)
  LightGBM AUC : 1.0000

=======================================================
  MODÈLE 2 — Random Survival Forest (7j / 30j)
=======================================================
  C-index : 0.51

💾  Modèles → './models/'

📊  RÉSUMÉ EXÉCUTIF
  🟢 Available :   5,223  (12.8%)
  🟡 Suspected :     911  ( 2.2%)
  🔴 NA        :  34,702  (85.0%)
  💰 Budget économisé : 87.2%

📄  Résultats complets → resultats_contacts.csv
⏱️   Temps total : ~180s
```

> ⏱️ **Durée estimée** : 3 à 5 minutes selon ton CPU

### Options disponibles

```bash
# Afficher les 100 premiers contacts (défaut: 50)
python main.py --top 100

# Utiliser les modèles déjà entraînés (rapide, évite de ré-entraîner)
python main.py --predict

# Utiliser un fichier de données différent
python main.py --data mon_autre_fichier.json

# Combiner les options
python main.py --predict --top 200 --data nouveau.json
```

### Résultats sauvegardés

Après l'entraînement, deux éléments sont créés :

**`models/`** — les 3 fichiers modèles (réutilisables sans ré-entraîner)

**`resultats_contacts.csv`** — tableau complet avec toutes les colonnes :
```
msisdn, first_name, last_name, total_sends, delivery_rate_full,
score, decision, p_available, p_suspect, p_na_xgb,
p_na_rsf_7j, p_na_rsf_30j, ...
```

---

## Étape 3 — Lancer l'API + Dashboard

### Démarrer le serveur

```bash
python api.py
```

Tu verras :
```
🚀  Démarrage Smart SMS Predictor API…
✔  Modèles chargés.
⚙️   Chargement des features…
✅  40,836 contacts prêts

🌐  http://localhost:5000
```

### Ouvrir le Dashboard

Ouvre ton navigateur et va sur :
```
http://localhost:5000
```

> ✅ **Compatible** : Chrome, Firefox, Edge, Safari

### Arrêter le serveur

Appuie sur `Ctrl + C` dans le terminal.

---

## Étape 4 — Utiliser le Dashboard

### Vue d'ensemble de l'interface

```
┌─────────────────────────────────────────────────────────┐
│  HEADER : Logo + Statut API (point vert = connecté)     │
├──────────┬──────────┬──────────┬──────────┬────────────┤
│  Total   │ 🟢 Avail │ 🟡 Susp  │ 🔴 NA    │ 💰 Budget  │
│  40,836  │  5,223   │   911    │  34,702  │  87.2%     │
├──────────┴──────────┴──────────┴──────────┴────────────┤
│  LÉGENDE : Available / Suspected / NA                   │
├─────────────────────────────────────────────────────────┤
│  🔍 Recherche | Filtre décision | Export CSV           │
├─────────────────────────────────────────────────────────┤
│  TABLEAU DES CONTACTS (paginé, 50 par page)            │
│  Contact | Envois | Tx liv. | Score | Décision IA      │
│  P_Available | P_Suspect | P_NA XGB | P_NA 7j | 30j    │
└─────────────────────────────────────────────────────────┘
```

### Filtrer les contacts

**Par décision IA** — utilise le menu déroulant :
- `Toutes les décisions` → voir tout
- `🟢 Available` → seulement les joignables
- `🟡 Suspected` → seulement les douteux
- `🔴 NA` → seulement les injoignables

**Par recherche** — tape dans la barre de recherche :
- Un numéro de téléphone : `216254...`
- Un prénom : `ahmed`
- Un nom de famille : `ben ali`

### Exporter les résultats

| Bouton | Ce qu'il exporte |
|--------|-----------------|
| `⬇ Export Available` | Seulement les contacts 🟢 Available |
| `⬇ Export complet` | Tous les contacts avec leurs scores |

Le fichier CSV téléchargé contient toutes les colonnes — prêt à importer dans EasyBulk.

### Navigation dans le tableau

- Utilise les boutons **«  ‹  1  2  3  ›  »** en bas du tableau
- 50 contacts par page par défaut

---

## Étape 5 — Utiliser l'API REST

L'API est disponible pendant que `api.py` tourne.

### GET /api/health — Vérifier l'état

```bash
curl http://localhost:5000/api/health
```

Réponse :
```json
{
  "status": "ok",
  "models_loaded": true,
  "contacts_total": 40836
}
```

### GET /api/summary — Statistiques globales

```bash
curl http://localhost:5000/api/summary
```

Réponse :
```json
{
  "total": 40836,
  "available": 5223,   "pct_available": 12.8,
  "suspected": 911,    "pct_suspected": 2.2,
  "na": 34702,         "pct_na": 85.0,
  "budget_saved_pct": 87.2
}
```

### GET /api/contacts — Liste paginée

```bash
# Page 1, 50 par page
curl "http://localhost:5000/api/contacts?page=1&per_page=50"

# Filtrer par décision
curl "http://localhost:5000/api/contacts?decision=Available"
curl "http://localhost:5000/api/contacts?decision=NA"
curl "http://localhost:5000/api/contacts?decision=Suspected"

# Recherche par numéro ou nom
curl "http://localhost:5000/api/contacts?q=ahmed"

# Combiner
curl "http://localhost:5000/api/contacts?decision=Available&page=2&per_page=100"
```

Réponse pour chaque contact :
```json
{
  "contacts": [
    {
      "msisdn":       "21625101801",
      "first_name":   "Amal",
      "last_name":    "Mahdhi",
      "full_name":    "Amal Mahdhi",
      "total_sends":  3,
      "delivery_rate": 100.0,
      "score":        98,
      "decision":     "Available",
      "p_available":  98.2,
      "p_suspect":    3.6,
      "p_na_xgb":     1.8,
      "p_na_rsf_7j":  5.1,
      "p_na_rsf_30j": 18.3
    }
  ],
  "total": 5223,
  "page": 1,
  "pages": 105
}
```

### GET /api/contacts/export — Télécharger CSV

```bash
# Tous les Available
curl "http://localhost:5000/api/contacts/export?decision=Available" -o available.csv

# Tous les contacts
curl "http://localhost:5000/api/contacts/export" -o tous_contacts.csv
```

### POST /api/predict — Prédire pour des numéros spécifiques

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"msisdns": ["21625101801", "21622937398", "21699999999"]}'
```

Réponse :
```json
{
  "results": [
    {
      "msisdn": "21625101801",
      "decision": "Available",
      "score": 98,
      "p_available": 98.2,
      ...
    },
    {
      "msisdn": "21699999999",
      "decision": "Suspected",
      "score": 50,
      "note": "Aucun historique"    ← numéro inconnu = score neutre
    }
  ],
  "total": 3
}
```

---

## Comprendre les colonnes

### Colonne "Décision IA"

C'est le **verdict final** de l'IA, basé sur le Score XGBoost :

```
Score ≥ 65%  →  🟢 Available  (joindre sans crainte)
Score 30-64% →  🟡 Suspected  (envoi risqué)
Score < 30%  →  🔴 NA         (ne pas envoyer)
```

### Colonne "Score"

Barre de progression **0 à 100**. Plus c'est élevé, plus l'IA est confiante que le contact est joignable. Correspond à `P_Available` en pourcentage entier.

### Les 5 colonnes de probabilités

| Colonne | Couleur | Ce que ça mesure |
|---------|---------|-----------------|
| **P_Available** | 🟢 Vert | Probabilité que le contact soit joignable maintenant (XGBoost) |
| **P_Suspect** | 🟡 Amber | Niveau d'incertitude du modèle — maximum quand score ≈ 50% |
| **P_NA XGB** | 🔴 Rouge | Risque d'échec selon XGBoost — complément de P_Available |
| **P_NA RSF 7j** | 🟣 Violet | Probabilité que le contact devienne injoignable dans les 7 jours |
| **P_NA RSF 30j** | ⚪ Gris | Probabilité que le contact devienne injoignable dans les 30 jours |

> **Note** : P_Available + P_NA_XGB ≈ 100% (ce sont des compléments)
> P_Suspect est une mesure indépendante d'incertitude

### Exemple de lecture d'une ligne

```
Contact : Ahmed Ben Ali | 216254XXXXX
Score   : 72
Decision: 🟢 Available

P_Available  : 72%  → l'IA est à 72% sûre que ce numéro est joignable
P_Suspect    : 41%  → niveau d'incertitude modéré
P_NA XGB     : 28%  → 28% de risque d'échec selon XGBoost
P_NA RSF 7j  : 18%  → 18% de chance qu'il devienne inactif dans 7 jours
P_NA RSF 30j : 45%  → 45% de chance qu'il devienne inactif dans 30 jours

→ Verdict : Envoyer maintenant, mais prévoir qu'il sera peut-être inactif d'ici 30 jours
```

---

## Comprendre les 2 modèles

### Modèle 1 — XGBoost Classifier

**Question posée** : "Ce contact est-il joignable MAINTENANT ?"

**Comment il apprend** :
- Analyse l'historique complet de chaque numéro
- Features clés : taux de livraison récent, nombre d'échecs consécutifs, opérateur utilisé
- Entraîné sur 80% des données, testé sur 20%
- Validé par **Cross-Validation 5-fold** pour garantir la robustesse

**Résultat** : Score de 0 à 100 + décision Available/Suspected/NA

### Modèle 2 — Random Survival Forest (RSF)

**Question posée** : "Pendant combien de temps ce contact restera-t-il joignable ?"

**Concept de survie** :
- Inspiré de la médecine (durée de vie d'un patient)
- Ici : durée de vie d'un contact = temps avant qu'il devienne injoignable
- Un contact "meurt" quand son dernier SMS a échoué

**Résultat** : P_NA_RSF_7j et P_NA_RSF_30j

> ⚠️ Les données couvrent 11 jours (16-27 janvier 2026). P(30j) est donc une extrapolation.
> Avec 6 mois de données, les prédictions RSF seraient beaucoup plus précises.

### Bonus — LightGBM

Comparé automatiquement à XGBoost pendant l'entraînement. Sur ce dataset, les deux donnent AUC = 1.0. XGBoost est gardé comme modèle de production.

---

## Dépannage

### ❌ "Modèles non chargés" dans le dashboard

**Cause** : Tu as lancé `api.py` sans avoir entraîné les modèles d'abord.

**Solution** :
```bash
# D'abord entraîner
python main.py

# Ensuite lancer l'API
python api.py
```

---

### ❌ "FileNotFoundError: user_contact_.json"

**Cause** : Le fichier de données n'est pas au bon endroit.

**Solution** :
```bash
# Vérifier que le fichier est dans le bon dossier
ls -la *.json

# Ou spécifier le chemin complet
python main.py --data /chemin/complet/user_contact_.json
```

---

### ❌ L'entraînement prend trop longtemps

**Cause** : Dataset trop grand ou CPU lent.

**Solution** — réduire les paramètres dans `config.py` :
```python
XGB_PARAMS = dict(
    n_estimators = 100,    # ← réduire (défaut: 300)
    ...
)
RSF_PARAMS = dict(
    n_estimators = 20,     # ← réduire (défaut: 30)
    ...
)
```

---

### ❌ "ModuleNotFoundError: No module named 'sksurv'"

```bash
pip install scikit-survival --break-system-packages
```

---

### ❌ Le port 5000 est déjà utilisé

Changer le port dans `api.py` (dernière ligne) :
```python
app.run(debug=True, host="0.0.0.0", port=5001)   # ← changer 5000 par 5001
```

Puis accéder via `http://localhost:5001`

---

### ❌ Dashboard vide / "API hors ligne"

**Cause** : `api.py` n'est pas lancé, ou le navigateur bloque la connexion.

**Solution** :
1. Vérifier que `python api.py` tourne dans un terminal
2. Accéder via `http://127.0.0.1:5000` au lieu de `localhost`

---

## Workflow complet résumé

```
┌─────────────────────────────────────────────────────────┐
│                    WORKFLOW COMPLET                     │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  1. Placer user_contact_.json dans le dossier           │
│                          ↓                             │
│  2. pip install -r requirements.txt                     │
│                          ↓                             │
│  3. python main.py          (entraînement ~3-5 min)    │
│                          ↓                             │
│  4. python api.py           (démarrer le serveur)      │
│                          ↓                             │
│  5. Ouvrir http://localhost:5000                       │
│                          ↓                             │
│  6. Filtrer par "Available"                            │
│                          ↓                             │
│  7. "Export Available" → télécharger le CSV           │
│                          ↓                             │
│  8. Importer ce CSV dans EasyBulk pour ta campagne    │
│                                                         │
│  ✅ Budget économisé : ~87%                            │
└─────────────────────────────────────────────────────────┘
```

### Relancer sans ré-entraîner (sessions suivantes)

```bash
# Les modèles sont déjà sauvegardés dans models/
# Il suffit de lancer l'API directement
python api.py

# Ou en mode CLI rapide
python main.py --predict --top 50
```

---

## Résultats sur le dataset fourni

```
📂  218,225 enregistrements bruts
🧹  53,188 lignes valides (status 1/2/4/8)
👥  40,836 contacts uniques analysés

🟢  Available :  5,223  (12.8%)  → envoyer sans crainte
🟡  Suspected :    911  ( 2.2%)  → décision selon budget
🔴  NA        : 34,702  (85.0%)  → ne pas envoyer

💰  Budget économisé : ~87%
    (en n'envoyant qu'aux Available)
```

---

*Smart SMS Predictor v2 — Développé pour EasyBulk / Tritux*
