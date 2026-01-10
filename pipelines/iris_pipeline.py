from zenml import pipeline
from steps import load_data, train_model, evaluate_model

@pipeline
def iris_pipeline():
    X, y = load_data()
    model, X_test, y_test = train_model(X, y)
    evaluate_model(model, X_test, y_test)
