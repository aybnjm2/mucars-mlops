"""Étape 7 : enregistrer le meilleur modèle et le promouvoir en production."""
import mlflow
import yaml
from mlflow import MlflowClient

NOM_MODELE = "mucars-prix-modele"
ALIAS = "production"


def main():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    ent = params["entrainement"]

    mlflow.set_tracking_uri(ent["mlflow_uri"])
    client = MlflowClient()

    # 1. Meilleur run de l'expérience (MAE la plus basse)
    experience = client.get_experiment_by_name(ent["experience_mlflow"])
    runs = client.search_runs(
        [experience.experiment_id],
        filter_string="metrics.mae > 0",
        order_by=["metrics.mae ASC"],
        max_results=1,
    )
    meilleur = runs[0]
    mae = meilleur.data.metrics["mae"]
    print(f"Meilleur run : {meilleur.info.run_name} (MAE = {mae:,.0f})")

    # 2. Enregistrer ce modèle dans le registre
    version = mlflow.register_model(f"runs:/{meilleur.info.run_id}/modele", NOM_MODELE)
    client.set_model_version_tag(NOM_MODELE, version.version, "mae", str(mae))
    client.set_model_version_tag(NOM_MODELE, version.version, "run", meilleur.info.run_name)

    # 3. Comparer avec le modèle actuellement en production
    try:
        actuel = client.get_model_version_by_alias(NOM_MODELE, ALIAS)
        mae_actuelle = float(actuel.tags["mae"])
    except Exception:
        actuel, mae_actuelle = None, None

    if actuel is None or mae < mae_actuelle:
        client.set_registered_model_alias(NOM_MODELE, ALIAS, version.version)
        print(f"Version {version.version} promue en production.")
    else:
        print(f"Version {version.version} non promue "
              f"(production actuelle : MAE = {mae_actuelle:,.0f}).")


if __name__ == "__main__":
    main()