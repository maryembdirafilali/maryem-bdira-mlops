import argparse
import subprocess  # nosec B404
import sys
import time
import urllib.request
from typing import Optional

from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    prepare_data,
    save_model,
    train_model,
)

MLFLOW_URL = "http://127.0.0.1:5000"


def mlflow_is_up():
    """Return True if the MLflow server answers on /health."""
    try:
        url = MLFLOW_URL + "/health"
        with urllib.request.urlopen(url, timeout=2) as resp:  # nosec B310
            return resp.status == 200
    except Exception:
        return False


@task(name="start-mlflow")
def start_mlflow_task():
    if mlflow_is_up():
        print("MLflow tourne deja sur", MLFLOW_URL)
        return True
    log = open("mlflow.log", "a")
    subprocess.Popen(  # nosec B603
        [
            sys.executable,
            "-m",
            "mlflow",
            "server",
            "--backend-store-uri",
            "sqlite:///mlflow.db",
            "--host",
            "0.0.0.0",
            "--port",
            "5000",
        ],
        stdout=log,
        stderr=log,
        start_new_session=True,
    )
    for _ in range(30):
        if mlflow_is_up():
            print("MLflow demarre sur", MLFLOW_URL)
            return True
        time.sleep(1)
    raise RuntimeError("MLflow n'a pas demarre, voir mlflow.log")


@task(name="stop-mlflow")
def stop_mlflow_task():
    subprocess.run(["pkill", "-f", "mlflow server"], check=False)  # nosec B603 B607
    print("MLflow arrete")


@task(name="prepare")
def prepare_task():
    return prepare_data()


@task(name="train")
def train_task(x_train, y_train, n_estimators, max_depth):
    return train_model(x_train, y_train, n_estimators=n_estimators, max_depth=max_depth)


@task(name="evaluate")
def evaluate_task(model, x_test, y_test, run_id):
    return evaluate_model(model, x_test, y_test, run_id)


@task(name="save")
def save_task(model):
    save_model(model)


@flow(name="mlflow-start")
def mlflow_start_flow():
    start_mlflow_task()


@flow(name="mlflow-stop")
def mlflow_stop_flow():
    stop_mlflow_task()


@flow(name="train")
def train_flow(n_estimators: int = 100, max_depth: Optional[int] = None):
    x_train, x_test, y_train, y_test = prepare_task()
    model, run_id = train_task(x_train, y_train, n_estimators, max_depth)
    accuracy = evaluate_task(model, x_test, y_test, run_id)
    save_task(model)
    return accuracy


@flow(name="full")
def full_flow(n_estimators: int = 100, max_depth: Optional[int] = None):
    start_mlflow_task()
    return train_flow(n_estimators, max_depth)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--flow",
        default="train",
        choices=["train", "mlflow-start", "mlflow-stop", "full"],
    )
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=None)
    args = parser.parse_args()

    if args.flow == "mlflow-start":
        mlflow_start_flow()
    elif args.flow == "mlflow-stop":
        mlflow_stop_flow()
    elif args.flow == "full":
        full_flow(args.n_estimators, args.max_depth)
    else:
        train_flow(args.n_estimators, args.max_depth)
