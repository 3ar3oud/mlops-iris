from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def main():
    # Charger le dataset Iris
    data = load_iris()
    X = data.data
    y = data.target

    # Split train / test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Modèle baseline
    model = LogisticRegression(max_iter=200)

    # Entraînement
    model.fit(X_train, y_train)

    # Prédiction
    y_pred = model.predict(X_test)

    # Évaluation
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy du modèle : {acc:.4f}")

if __name__ == "__main__":
    main()
