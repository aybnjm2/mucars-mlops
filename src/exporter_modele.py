"""Étape 10a : exporter le modèle de production dans un dossier autonome."""
import shutil

import mlflow
import yaml

with open("params.yaml") as f:
    params = yaml.safe_load(f)

mlflow.set_tracking_uri(params["entrainement"]["mlflow_uri"])
modele = mlflow.sklearn.load_model("models:/mucars-prix-modele@production")

shutil.rmtree("modele_prod", ignore_errors=True)
mlflow.sklearn.save_model(modele, "modele_prod", serialization_format="cloudpickle")
print("Modèle exporté dans modele_prod/")