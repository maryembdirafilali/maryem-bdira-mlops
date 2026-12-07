import subprocess  # nosec B404

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import LabelEncoder, StandardScaler  # noqa: E402

# Configuration MLflow : avant tout autre appel MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("churn-prediction")

TEST_SIZE = 0.2
RANDOM_STATE = 1
FEATURE_COLUMNS = []


def get_git_commit():
    """Return the short hash of the current Git commit."""
    try:
        out = subprocess.check_output(  # nosec B603 B607
            ["git", "rev-parse", "--short", "HEAD"]
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def prepare_data(data_path="Churn_Modelling.csv"):
    """Load the CSV, preprocess it and return scaled train/test sets."""
    encoder = LabelEncoder()
    data = pd.read_csv(data_path)
    data = data.drop(["Surname", "Geography"], axis=1)
    data["Gender"] = encoder.fit_transform(data["Gender"])
    data = data.dropna()
    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]
    FEATURE_COLUMNS.clear()
    FEATURE_COLUMNS.extend(X.columns.tolist())
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    joblib.dump(scaler, "scaler.joblib")
    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train, n_estimators=100, max_depth=None):
    """Train a RandomForest, log it in MLflow, return (model, run_id)."""
    run_name = f"rf-{n_estimators}-arbres-prof-{max_depth}"
    with mlflow.start_run(run_name=run_name) as run:
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=RANDOM_STATE,
        )
        model.fit(x_train, y_train)

        mlflow.log_params(
            {
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "test_size": TEST_SIZE,
                "random_state": RANDOM_STATE,
                "n_train_samples": x_train.shape[0],
                "n_features": x_train.shape[1],
            }
        )

        mlflow.set_tags(
            {
                "author": "votre_nom",
                "model_name": "RandomForestClassifier",
                "git_commit": get_git_commit(),
            }
        )

        if FEATURE_COLUMNS:
            example = pd.DataFrame(x_train[:5], columns=FEATURE_COLUMNS)
        else:
            example = x_train[:5]
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            input_example=example,
        )
        run_id = run.info.run_id
    return model, run_id


def evaluate_model(model, x_test, y_test, run_id=None):
    """Compute metrics; if run_id is given, log them in that MLflow run."""
    y_pred = model.predict(x_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }
    print(f"Accuracy: {metrics['accuracy']}")

    if run_id is not None:
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(metrics)
            ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
            plt.title("Matrice de confusion")
            plt.savefig("confusion_matrix.png", bbox_inches="tight")
            plt.close()
            mlflow.log_artifact("confusion_matrix.png")
    return metrics["accuracy"]


def predict(features, model_path="model.joblib"):
    """Load the saved model and predict on already scaled features."""
    model = joblib.load(model_path)
    return model.predict(features)


def save_model(model, model_path="model.joblib"):
    """Save the trained model to disk with joblib."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    """Load a saved model from disk and return it."""
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model
