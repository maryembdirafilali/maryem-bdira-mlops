from prefect import serve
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

# Sans fuseau explicite, Prefect utilise l'UTC (1 h de decalage avec Tunis)
TIMEZONE = "Africa/Tunis"


def cron(expression):
    """Planification cron dans le fuseau de Tunis."""
    return CronSchedule(cron=expression, timezone=TIMEZONE)


if __name__ == "__main__":
    serve(
        # pipeline complet : chaque nuit a 02:00
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedule=cron("0 2 * * *"),
            tags=["full-pipeline", "mlops"],
        ),
        # reentrainement : chaque lundi a 03:00
        train_flow.to_deployment(
            name="ml-pipeline-train",
            schedule=cron("0 3 * * 1"),
            tags=["training", "mlops"],
        ),
        # prediction : toutes les heures
        predict_flow.to_deployment(
            name="ml-pipeline-predict",
            schedule=cron("0 * * * *"),
            tags=["prediction", "mlops"],
        ),
        # lancement manuel uniquement (bouton "Run" ou prefect deployment run)
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate", tags=["evaluation", "mlops"]
        ),
        install_flow.to_deployment(name="ml-pipeline-install", tags=["setup", "mlops"]),
        clean_flow.to_deployment(
            name="ml-pipeline-clean", tags=["maintenance", "mlops"]
        ),
        code_flow.to_deployment(name="ml-pipeline-code", tags=["code", "mlops"]),
    )
