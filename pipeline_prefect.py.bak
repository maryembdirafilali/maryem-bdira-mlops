import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import urllib.error

from prefect import flow, task, get_run_logger

from model_pipeline import (
    prepare_data,
    train_model,
    save_model,
    load_model,
    evaluate_model,
    predict,
)

# Fichiers controles par les etapes qualite/securite
PROJECT_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]

REPO_URL = "https://github.com/maryembdirafilali/maryem-bdira-mlops.git"

GENERATED_PATTERNS = ["*.pkl", "*.joblib", "*.h5", "*.pt", ".coverage"]
GENERATED_DIRS = ["__pycache__", ".pytest_cache"]

# Configuration des services
API_HOST = "127.0.0.1"
API_PORT = 8001
API_URL = f"http://{API_HOST}:{API_PORT}/docs"

STREAMLIT_PORT = 8501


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
        raise RuntimeError(
            f"Echec ({result.returncode}) : {' '.join(cmd)}"
        )

    return result.returncode


# ------------------------------------------------------------------
# TASK GIT
# ------------------------------------------------------------------

@task(name="fetch_project")
def fetch_project():
    if os.path.isdir(".git"):
        run_cmd(["git", "pull", "--autostash", "origin", "main"])
    else:
        run_cmd(["git", "clone", REPO_URL, "project_clone"])


# ------------------------------------------------------------------
# TASKS DEPENDANCES
# ------------------------------------------------------------------

@task(name="install_dependencies")
def install_dependencies():
    run_cmd([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-r",
        "requirements.txt"
    ])


# ------------------------------------------------------------------
# TASKS QUALITE ET SECURITE
# ------------------------------------------------------------------

@task(name="format_code")
def format_code():
    run_cmd([
        sys.executable,
        "-m",
        "black",
        *PROJECT_FILES
    ])


@task(name="quality_code")
def quality_code():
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
    run_cmd(
        [
            sys.executable,
            "-m",
            "bandit",
            "-q",
            *PROJECT_FILES
        ],
        check=False,
    )


@task(name="unit_tests")
def unit_tests():
    run_cmd([
        sys.executable,
        "-m",
        "pytest",
        "-v",
        "test_model_pipeline.py"
    ])


# ------------------------------------------------------------------
# TASKS DATA ET MODELE
# ------------------------------------------------------------------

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

    logger.info(
        "Supprime : %s",
        removed if removed else "rien a nettoyer"
    )


# ------------------------------------------------------------------
# FLOWS EXISTANTS
# ------------------------------------------------------------------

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


# ------------------------------------------------------------------
# DEPLOIEMENT FASTAPI ET STREAMLIT
# ------------------------------------------------------------------

def start_api_process():
    """Demarre FastAPI en arriere-plan sur le port 8001."""
    logger = get_run_logger()

    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--host",
        "0.0.0.0",
        "--port",
        str(API_PORT),
    ]

    logger.info("Demarrage de FastAPI sur le port %s", API_PORT)

    return subprocess.Popen(cmd)


def start_ui_process():
    """Demarre Streamlit en arriere-plan sur le port 8501."""
    logger = get_run_logger()

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "streamlit_app.py",
        "--server.port",
        str(STREAMLIT_PORT),
        "--server.headless",
        "true",
    ]

    logger.info("Demarrage de Streamlit sur le port %s", STREAMLIT_PORT)

    return subprocess.Popen(cmd)


def wait_for_api(process, timeout=30):
    """Attend que FastAPI reponde avant de lancer Streamlit."""
    logger = get_run_logger()
    start_time = time.time()

    while time.time() - start_time < timeout:

        if process.poll() is not None:
            raise RuntimeError(
                "FastAPI s'est arrete avant de devenir disponible."
            )

        try:
            with urllib.request.urlopen(API_URL, timeout=2) as response:
                if response.status == 200:
                    logger.info("FastAPI est pret.")
                    return

        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(1)

    raise RuntimeError(
        "FastAPI ne repond pas apres 30 secondes."
    )


def stop_process(process, service_name):
    """Arrete proprement un service."""
    logger = get_run_logger()

    if process is not None and process.poll() is None:
        logger.info("Arret de %s...", service_name)

        process.terminate()

        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            logger.warning("Arret force de %s", service_name)
            process.kill()
            process.wait()


@flow(name="API")
def api_flow():
    """Lance uniquement FastAPI."""
    process = None

    try:
        process = start_api_process()
        wait_for_api(process)

        get_run_logger().info(
            "FastAPI disponible : http://localhost:8001/docs"
        )

        process.wait()

    finally:
        stop_process(process, "FastAPI")


@flow(name="UI")
def ui_flow():
    """Lance uniquement Streamlit."""
    process = None

    try:
        process = start_ui_process()

        get_run_logger().info(
            "Streamlit disponible : http://localhost:8501"
        )

        process.wait()

    finally:
        stop_process(process, "Streamlit")


@flow(name="Deploy FastAPI + Streamlit")
def deploy_flow():
    """Lance FastAPI puis Streamlit et garde les deux actifs."""
    api_process = None
    ui_process = None

    try:
        # 1. Demarrer FastAPI
        api_process = start_api_process()

        # 2. Attendre que l'API soit prete
        wait_for_api(api_process)

        # 3. Demarrer Streamlit
        ui_process = start_ui_process()

        get_run_logger().info(
            "Deploiement termine avec succes."
        )
        get_run_logger().info(
            "FastAPI : http://localhost:8001/docs"
        )
        get_run_logger().info(
            "Streamlit : http://localhost:8501"
        )
        get_run_logger().info(
            "Les deux services restent actifs. CTRL+C pour arreter."
        )

        # 4. Garder les deux services actifs
        while True:

            if api_process.poll() is not None:
                raise RuntimeError("FastAPI s'est arrete.")

            if ui_process.poll() is not None:
                raise RuntimeError("Streamlit s'est arrete.")

            time.sleep(2)

    finally:
        # 5. Arreter les deux services
        stop_process(ui_process, "Streamlit")
        stop_process(api_process, "FastAPI")


# ------------------------------------------------------------------
# MENU DES FLOWS
# ------------------------------------------------------------------

FLOWS = {
    "all": all_flow,
    "code": code_flow,
    "install": install_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
    "clean": clean_flow,
    "api": api_flow,
    "ui": ui_flow,
    "deploy": deploy_flow,
}


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Orchestration de la pipeline MLOps avec Prefect"
    )

    parser.add_argument(
        "--flow",
        choices=FLOWS.keys(),
        default="deploy"
    )

    args = parser.parse_args()

    FLOWS[args.flow]()
