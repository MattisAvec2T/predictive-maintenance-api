# Maintenance Prédictive Industrielle — API + Dashboard

Système de prédiction de panne dans les 24h (`failure_within_24h`) à partir des
capteurs machine (vibration, température, pression, RPM, etc.), industrialisé
sous forme d'une API REST (FastAPI) et d'un dashboard décisionnel (Streamlit).

## Prérequis avant le premier lancement : le dataset

Le dataset brut **n'est pas versionné dans le dépôt Git** (`.gitignore` exclut
`data/raw/*` pour ne pas committer de gros CSV). C'est le seul fichier à ajouter
manuellement avant de pouvoir lancer le projet (build Docker ou entraînement local) :
tout le reste (`data/processed/`, `models/*.pkl`, `.venv/`) est régénéré automatiquement.

| Fichier à ajouter | Où le placer | Source |
|---|---|---|
| `industrial_machine_maintenance.csv` | `data/raw/industrial_machine_maintenance.csv` | [Industrial Machine Predictive Maintenance (Kaggle)](https://www.kaggle.com/datasets/tatheerabbas/industrial-machine-predictive-maintenance) |

Sans ce fichier, `docker compose up -d --build` échoue à l'étape `RUN python
scripts/train.py` (et `python scripts/train.py` échoue de la même façon en local).

## Architecture

```
Dashboard (Streamlit, :8501)  --HTTP-->  API (FastAPI, :8000)  -->  Modèle (models/*.pkl)
```

Le dashboard n'a jamais accès aux modèles directement : il consomme uniquement
les endpoints de l'API (séparation Front / API / Modèle).

L'entraînement se fait **à la construction de l'image Docker de l'API** (`RUN python
scripts/train.py` dans `Dockerfile.api`) : les modèles et rapports sont générés une
fois et embarqués dans l'image, aucun fichier entraîné n'est laissé sur la machine hôte.
Docker met cette étape en cache et ne la rejoue que si le dataset (`data/raw/`) ou le
code d'entraînement (`src/`, `scripts/`) change.

- `scripts/train.py` : pipeline d'entraînement (indépendant des notebooks) — charge les
  données brutes, nettoie, rééquilibre les classes, entraîne et compare 3 modèles,
  sélectionne le candidat final, sauvegarde les artefacts dans `models/` et `reports/`.
- `src/` : modules réutilisés par le script d'entraînement et par l'API (`preprocessing`,
  `resampling`, `modeling`, `evaluation`, `explainability`).
- `app/` : API FastAPI (routes, schémas, service de prédiction).
- `dashboard/` : dashboard Streamlit (3 pages : Accueil, Prédiction, Comparaison des modèles).
- `notebooks/` : copies des notebooks d'exploration/EDA (Régression logistique, SVC,
  Gradient Boosting) — documentation du raisonnement, non exécutés par le pipeline productif.

## Schéma de features

Variables d'entrée (`failure_within_24h` comme cible) :

| Feature | Type | Description |
|---|---|---|
| `vibration_rms` | numérique | Vibration RMS du moteur |
| `temperature_motor` | numérique | Température moteur (°C) |
| `current_phase_avg` | numérique | Courant de phase moyen (A) |
| `pressure_level` | numérique | Niveau de pression (bar) |
| `rpm` | numérique | Vitesse de rotation |
| `hours_since_maintenance` | numérique | Heures depuis la dernière maintenance |
| `ambient_temp` | numérique | Température ambiante (°C) |
| `operating_mode` | catégorielle | Mode opératoire (normal / degraded / maintenance) |
| `machine_type` | catégorielle | Type de machine |

`rul_hours`, `estimated_repair_cost` et `failure_type` sont volontairement **exclues**
des features : ce sont d'autres variables cibles du dataset, les inclure fuiterait
l'information de panne directement dans le modèle (data leakage).

## Méthodologie (résumé — détails dans le rapport)

- **Rééquilibrage des classes** : Random Under-Sampling (même technique que les notebooks
  d'expérimentation), le dataset étant fortement déséquilibré (~15% de pannes).
- **Pas de fuite de données** : bornes IQR (outliers) et preprocessing (imputation, scaling,
  encodage) appris uniquement sur le train set (`sklearn.Pipeline` / `ColumnTransformer`).
- **3 modèles comparés** : Régression Logistique, SVM (noyau RBF), Gradient Boosting —
  mêmes hyperparamètres que les notebooks validés.
- **Validation croisée stratifiée** (5-fold) en complément du split train/test, pour
  vérifier que les résultats ne dépendent pas d'un découpage favorable.
- **Seuil de décision optimisé** par modèle (maximisation du F1 sur la classe positive),
  car le seuil par défaut de 0.5 n'est pas adapté à un problème déséquilibré.
- **Métriques adaptées** : Recall, Precision, F1, ROC-AUC et **PR-AUC** sur la classe
  positive (l'accuracy seule masque la performance sur la classe rare).
- **Sélection du modèle final** : meilleur PR-AUC (robuste au choix de seuil), recall
  en cas d'égalité.
- **Explicabilité** : importance native + permutation importance (vision globale),
  SHAP par prédiction individuelle (vision locale, exposée par l'API et le dashboard).

## Lancer l'application

### Avec Docker (recommandé — démarrage en une commande)

```bash
docker compose up -d --build
```

- API : http://localhost:8000 (documentation interactive : http://localhost:8000/docs)
- Dashboard : http://localhost:8501

Le premier `--build` entraîne les 3 modèles pendant la construction de l'image
(quelques dizaines de secondes) ; les démarrages suivants réutilisent l'image déjà
construite et démarrent instantanément, sans réentraîner.

Pour arrêter : `docker compose down`. Pour forcer un réentraînement (ex. après avoir
changé le dataset ou le code de `src/`/`scripts/`) : `docker compose build --no-cache api`
puis `docker compose up -d`.

### En local, sans Docker (développement/expérimentation)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r dashboard/requirements.txt

python scripts/train.py   # entraîne les 3 modèles, écrit models/*.pkl, models/metadata.json,
                           # reports/results.json, reports/feature_importance.json
pytest -q                 # lance la suite de tests

# terminal 1 — API sur :8000
uvicorn app.main:app --reload --port 8000

# terminal 2 — dashboard sur :8501
API_URL=http://localhost:8000 streamlit run dashboard/app.py
```

## Endpoints de l'API

| Méthode & route | Description |
|---|---|
| `GET /health` | Vérifie que le service et le modèle sont opérationnels |
| `GET /model-info` | Modèle en production, seuil, métriques, feature importance |
| `GET /models/compare` | Tableau comparatif des 3 modèles entraînés |
| `POST /predict` | Prédiction de panne à partir des capteurs (voir exemple ci-dessous) |

Exemple :

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "vibration_rms": 0.45, "temperature_motor": 72.3, "current_phase_avg": 12.1,
    "pressure_level": 3.2, "rpm": 1500, "hours_since_maintenance": 120,
    "ambient_temp": 22.5, "operating_mode": "normal", "machine_type": "pump"
  }'
```

Réponse :

```json
{
  "failure_within_24h": true,
  "probability": 0.94,
  "threshold_used": 0.42,
  "risk_level": "Élevé",
  "model_used": "gradient_boosting",
  "top_factors": [
    {"feature": "temperature_motor", "contribution": 0.5, "direction": "augmente le risque"}
  ]
}
```

En cas d'entrée invalide (champ manquant, hors plage), l'API répond `422` avec un
message structuré `{"success": false, "message": ..., "details": [...]}`.

## Limites connues

- Le rééquilibrage (Random Under-Sampling) est appliqué avant le split train/test,
  comme dans les notebooks d'expérimentation : le jeu de test évalue donc les modèles
  sur une distribution équilibrée, pas sur la distribution réelle (~15% de pannes).
  Les métriques de production réelles seront probablement différentes.
- Un seul run d'entraînement (pas de recherche d'hyperparamètres automatisée) : les
  hyperparamètres reprennent ceux validés manuellement dans les notebooks.
- L'explication locale (SHAP) recalcule une explication à chaque appel `/predict`
  (~1s) : acceptable pour une démonstration, à optimiser (cache, pré-calcul) pour
  un usage à fort volume.
