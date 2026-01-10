import pandas as pd
import optuna
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.sklearn

# MLflow config
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("iris-optuna")

# Charger les données versionnées
df = pd.read_csv("data/raw/iris.csv")
X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

def objective(trial):
    C = trial.suggest_float("C", 0.01, 10.0, log=True)

    model = LogisticRegression(C=C, max_iter=200)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    with mlflow.start_run(nested=True):
        mlflow.log_param("C", C)
        mlflow.log_metric("accuracy", acc)

    return acc

def main():
    with mlflow.start_run(run_name="optuna-study"):
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=10)

        best_params = study.best_params
        best_value = study.best_value

        mlflow.log_params(best_params)
        mlflow.log_metric("best_accuracy", best_value)

        # Entraîner le meilleur modèle
        best_model = LogisticRegression(
            C=best_params["C"], max_iter=200
        )
        best_model.fit(X_train, y_train)

        mlflow.sklearn.log_model(best_model, "best_model")

        print("Best params:", best_params)
        print("Best accuracy:", best_value)

if __name__ == "__main__":
    main()
