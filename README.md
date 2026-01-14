# Projet MLOps – Iris Classification (MLflow, Optuna, FastAPI, Docker)

## 1. Vue d’ensemble

Ce projet démontre un **pipeline MLOps complet** autour du dataset Iris :

* Entraînement classique
* Optimisation d’hyperparamètres avec Optuna
* Versioning et registry avec MLflow
* Déploiement via FastAPI
* Conteneurisation avec Docker
* Simulation **v1 → v2 + rollback**

---

## 2. Structure du projet

```
mlops-iris/
│
├── src/
│   ├── export_data.py
│   ├── train.py
│   ├── optuna_train.py
│   └── train_v2.py
│
├── api/
│   └── main.py
│
├── mlruns/
│   └── ... (artifacts MLflow)
│
├── mlflow.db
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## 3. Détails de chaque fichier

### src/export_data.py

* Charge le dataset Iris
* Sauvegarde les données (optionnel)
* Sert de **source de données reproductible**

### src/train.py

* Entraînement baseline (version v1)
* Modèle simple (ex: RandomForest ou LogisticRegression)
* Log :

  * paramètres
  * métriques
  * modèle dans MLflow

### src/optuna_train.py

* Optimisation des hyperparamètres avec Optuna
* Lance plusieurs essais
* Enregistre le **meilleur modèle** dans MLflow
* Enregistre le modèle dans le **Model Registry** sous le nom `iris-optuna`

### src/train_v2.py

* Nouvelle version du modèle (v2)
* Modification volontaire (hyperparamètres, features, algo)
* Sert à démontrer :

  * Promotion v2
  * Rollback vers v1

### api/main.py

* API FastAPI
* Charge le modèle depuis MLflow (`models:/iris-optuna@production`)
* Endpoint :

  * POST `/predict`
* Transforme l’input JSON → DataFrame compatible sklearn

---

## 4. Pourquoi il n’y a pas `schemas.py` et `utils.py` ?

➡️ **Ce n’est PAS un problème**.

Dans ton cas :

* Les schémas Pydantic sont définis directement dans `main.py`
* Il n’y a pas encore de fonctions utilitaires communes

💡 **Quand les ajouter ?**

* `schemas.py` : quand tu as plusieurs endpoints
* `utils.py` : quand tu dupliques du code (préprocessing, logging, etc.)

---

## 5. Commandes d’entraînement

### Entraînement baseline (v1)

```bash
python src/train.py
```

### Entraînement avec Optuna

```bash
python src/optuna_train.py
```

### Entraînement version v2

```bash
python src/train_v2.py
```

---

## 6. MLflow – vérification



```bash
mlflow ui ou     mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Puis ouvrir : [http://127.0.0.1:5000](http://127.0.0.1:5000)

Vérifier :

* Experiments
* Runs
* Registered Models → `iris-optuna`

---
Lance l'API :

Bash

uvicorn api.main:app --reload --port 8000
Fais le test (via le navigateur) : Va sur http://127.0.0.1:8000/docs, clique sur POST /predict, puis Try it out. Entre ces valeurs :

JSON

{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
## 7. Docker

### Build

```bash
docker build -t iris-api:final .
```


### Run

```bash
docker run -p 8000:8000 iris-api:final
```
docker logs -f dff6a4d87e4b
API disponible sur :

```
http://localhost:8000
```

---

## 8. Tests de l’API

### Test PowerShell

```powershell
Invoke-RestMethod \
  -Uri http://localhost:8000/predict \
  -Method POST \
  -ContentType "application/json" \
  -Body '{
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
  }'
```

### Résultat attendu

```json
{
  "prediction": 0
}
```

---

## 9. Simulation v1 → v2 + rollback (preuve)

1. Déployer v1 (production)
2. Tester l’API
3. Promouvoir v2 en production
4. Tester à nouveau
5. Rollback vers v1
6. Tester (résultat identique à v1)

---
