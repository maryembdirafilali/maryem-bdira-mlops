import argparse
from typing import Optional

from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    prepare_data,
    save_model,
    train_model,
)


@task(name="prepare")
def prepare_task():
    return prepare_data()


@task(name="train")
def train_task(x_train, y_train, n_estimators, max_depth):
    return train_model(
        x_train, y_train, n_estimators=n_estimators, max_depth=max_depth
    )


@task(name="evaluate")
def evaluate_task(model, x_test, y_test, run_id):
    return evaluate_model(model, x_test, y_test, run_id)


@task(name="save")
def save_task(model):
    save_model(model)


@flow(name="train")
def train_flow(n_estimators: int = 100, max_depth: Optional[int] = None):
    x_train, x_test, y_train, y_test = prepare_task()
    model, run_id = train_task(x_train, y_train, n_estimators, max_depth)
    accuracy = evaluate_task(model, x_test, y_test, run_id)
    save_task(model)
    return accuracy


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", default="train")
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=None)
    args = parser.parse_args()

    if args.flow == "train":
        train_flow(args.n_estimators, args.max_depth)
