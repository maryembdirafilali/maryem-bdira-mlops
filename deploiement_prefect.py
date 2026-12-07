import sys
import time
import subprocess
from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError

from prefect import flow, serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import (
    all_flow,
    train_flow,
    evaluate_flow,
    predict_flow,
    code_flow,
    install_flow,
    clean_flow,
)

# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

TIMEZONE = "Africa/Tunis"

API_HOST = "0.0.0.0"
API_PORT = 8001
API_URL = "http://127.0.0.1:8001/docs"

STREAMLIT_PORT = 8501


def cron(expression):
    """Planification cron dans le fuseau horaire de Tunis."""
    return CronSchedule(
        cron=expression,
        timezone=TIMEZONE
    )


# =====================================================
# FLOW : API + STREAMLIT
# =====================================================

@flow(name="api-streamlit")
def api_streamlit_flow():

    api_process = None
    streamlit_process = None

    try:
        # 1. Demarrer FastAPI
        print("Demarrage de FastAPI...")

        api_process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app:app",
                "--host",
                API_HOST,
                "--port",
                str(API_PORT)
            ],
            cwd=str(BASE_DIR)
        )

        # 2. Attendre que FastAPI soit disponible
        print("Attente du demarrage de FastAPI...")

        api_ready = False

        for _ in range(60):

            if api_process.poll() is not None:
                raise RuntimeError(
                    "FastAPI s'est arrete avant de demarrer."
                )

            try:
                with urlopen(API_URL, timeout=2):
                    api_ready = True
                    break

            except (URLError, TimeoutError, OSError):
                time.sleep(1)

        if not api_ready:
            raise RuntimeError(
                "FastAPI n'a pas demarre dans le delai prevu."
            )

        print("FastAPI demarre avec succes !")
        print("Documentation : http://localhost:8001/docs")

        # 3. Demarrer Streamlit
        print("Demarrage de Streamlit...")

        streamlit_process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "streamlit_app.py",
                "--server.port",
                str(STREAMLIT_PORT),
                "--server.headless",
                "true"
            ],
            cwd=str(BASE_DIR)
        )

        print("Streamlit demarre avec succes !")
        print("Interface : http://localhost:8501")

        # 4. Garder les deux services actifs
        print("FastAPI et Streamlit sont en cours d'execution.")

        while True:

            if api_process.poll() is not None:
                raise RuntimeError("FastAPI s'est arrete.")

            if streamlit_process.poll() is not None:
                raise RuntimeError("Streamlit s'est arrete.")

            time.sleep(2)

    finally:
        # 5. Arreter les services proprement
        print("Arret des services...")

        for process in [streamlit_process, api_process]:

            if process is not None and process.poll() is None:

                process.terminate()

                try:
                    process.wait(timeout=10)

                except subprocess.TimeoutExpired:
                    process.kill()

        print("Services arretes.")


# =====================================================
# DEPLOIEMENTS PREFECT
# =====================================================

if __name__ == "__main__":

    serve(

        # Pipeline complet : chaque nuit a 02:00
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedule=cron("0 2 * * *"),
            tags=["full-pipeline", "mlops"],
        ),

        # Reentrainement : chaque lundi a 03:00
        train_flow.to_deployment(
            name="ml-pipeline-train",
            schedule=cron("0 3 * * 1"),
            tags=["training", "mlops"],
        ),

        # Prediction : toutes les heures
        predict_flow.to_deployment(
            name="ml-pipeline-predict",
            schedule=cron("0 * * * *"),
            tags=["prediction", "mlops"],
        ),

        # Evaluation : lancement manuel
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate",
            tags=["evaluation", "mlops"],
        ),

        # Installation : lancement manuel
        install_flow.to_deployment(
            name="ml-pipeline-install",
            tags=["setup", "mlops"],
        ),

        # Nettoyage : lancement manuel
        clean_flow.to_deployment(
            name="ml-pipeline-clean",
            tags=["maintenance", "mlops"],
        ),

        # API + Streamlit : lancement manuel
        api_streamlit_flow.to_deployment(
            name="ml-api-streamlit",
            tags=["api", "streamlit", "deployment", "mlops"],
        ),

    )
