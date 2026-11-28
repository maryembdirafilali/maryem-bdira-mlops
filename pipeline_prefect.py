import argparse
import glob
import os
import shutil
import subprocess
import sys

from prefect import flow, task, get_run_logger

from model_pipeline import (
    prepare_data,
    train_model,
    save_model,
    load_model,
    evaluate_model,
    predict,
)

# Les etapes qualite/securite ne ciblent que ces 3 fichiers (pas le venv)
PROJECT_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]

REPO_URL = "https://github.com/maryembdirafilali/maryem-bdira-mlops.git"

# Fichiers generes par le projet, supprimes par le flow "clean"
# (a adapter au nom reel de ton fichier modele)
GENERATED_PATTERNS = ["*.pkl", "*.joblib", "*.h5", "*.pt", ".coverage"]
GENERATED_DIRS = ["__pycache__", ".pytest_cache"]


def run_cmd(cmd, check=True):
    """Execute une commande et envoie sa sortie dans les logs Prefect."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        logger.info(result.stdout)
    if result.stderr:
        logger.warning(result.stderr)
    if check and result.returncode != 0:
        raise RuntimeError(f"Echec ({result.returncode}) : {' '.join(cmd)}")
    return result.returncode


# ------------------------------------------------------------------ TASK git
@task(name="fetch_project")
def fetch_project():
    if os.path.isdir(".git"):
        # deja un depot : mise a jour (autostash garde les fichiers modifies par black)
        run_cmd(["git", "pull", "--autostash", "origin", "main"])
    else:
        run_cmd(["git", "clone", REPO_URL, "project_clone"])


# --------------------------------------------------------- TASKS dependances
@task(name="install_dependencies")
def install_dependencies():
    run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


# ------------------------------------------------------------ TASKS suivi du code
@task(name="format_code")
def format_code():
    run_cmd([sys.executable, "-m", "black", *PROJECT_FILES])


@task(name="quality_code")
def quality_code():
    # rapport affiche dans les logs, sans bloquer le pipeline
    run_cmd(
        [
            sys.executable,
            "-m",
            "flake8",
            "--max-line-length=88",
            "--extend-ignore=E203,W503",
            *PROJECT_FILES,
        ],
        check=False,
    )


@task(name="security_code")
def security_code():
    # rapport affiche dans les logs, sans bloquer le pipeline
    run_cmd([sys.executable, "-m", "bandit", "-q", *PROJECT_FILES], check=False)


@task(name="unit_tests")
def unit_tests():
    # bloque le pipeline si un test echoue
    run_cmd([sys.executable, "-m", "pytest", "-v", "test_model_pipeline.py"])


# ------------------------------------------------------------ TASKS data/modele
@task(name="prepare_data")
def prepare_data_task():
    return prepare_data()


@task(name="train_model")
def train_model_task(x_train, y_train):
    return train_model(x_train, y_train)


@task(name="save_model")
def save_model_task(model):
    save_model(model)


@task(name="load_model")
def load_model_task():
    return load_model()


@task(name="evaluate_model")
def evaluate_model_task(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


@task(name="predict")
def predict_task(x):
    return predict(x)


@task(name="clean_project")
def clean_project():
    logger = get_run_logger()
    removed = []
    for pattern in GENERATED_PATTERNS:
        for path in glob.glob(pattern):
            os.remove(path)
            removed.append(path)
    for folder in GENERATED_DIRS:
        if os.path.isdir(folder):
            shutil.rmtree(folder)
            removed.append(folder)
    logger.info("Supprime : %s", removed if removed else "rien a nettoyer")


# ------------------------------------------------------------------ FLOWS
@flow(name="install")
def install_flow():
    install_dependencies()


@flow(name="code")
def code_flow():
    fetch_project()
    install_dependencies()
    format_code()
    quality_code()
    security_code()
    unit_tests()


@flow(name="train")
def train_flow():
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)


@flow(name="evaluate")
def evaluate_flow():
    _, x_test, _, y_test = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, x_test, y_test)


@flow(name="predict")
def predict_flow():
    logger = get_run_logger()
    _, x_test, _, _ = prepare_data_task()
    predictions = predict_task(x_test[:10])
    logger.info("Predictions : %s", predictions)


@flow(name="clean")
def clean_flow():
    clean_project()


@flow(name="all")
def all_flow():
    # recuperation, controle du code, puis donnees, entrainement, sauvegarde, evaluation
    fetch_project()
    install_dependencies()
    format_code()
    quality_code()
    security_code()
    unit_tests()
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)
    evaluate_model_task(model, x_test, y_test)


FLOWS = {
    "all": all_flow,
    "code": code_flow,
    "install": install_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
    "clean": clean_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
