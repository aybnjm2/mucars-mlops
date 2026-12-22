"""Étape 6 : AutoML avec FLAML, suivi dans MLflow."""
import json
import os

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from flaml import AutoML
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

COLONNES_TEXTE = ["Brand", "Model", "Condition", "Gearbox", "Fuel",
                  "Origin", "First Owner", "Location", "Sector"]


def main():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    cible = params["donnees"]["colonne_cible"]
    ent = params["entrainement"]
    auto = params["automl"]

    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")
    X_train, y_train = train.drop(columns=[cible]), train[cible]
    X_test, y_test = test.drop(columns=[cible]), test[cible]

    # Même encodage que la baseline : la comparaison reste équitable
    encodage = ColumnTransformer(
        [("texte", OrdinalEncoder(handle_unknown="use_encoded_value",
                                  unknown_value=-1), COLONNES_TEXTE)],
        remainder="passthrough",
    )
    pipeline = Pipeline([("encodage", encodage), ("automl", AutoML())])
    modele = TransformedTargetRegressor(
        regressor=pipeline, func=np.log1p, inverse_func=np.expm1
    )

    mlflow.set_tracking_uri(ent["mlflow_uri"])
    mlflow.set_experiment(ent["experience_mlflow"])

    with mlflow.start_run(run_name="automl-flaml"):
        mlflow.log_params({
            "temps_secondes": ent["temps_automl_secondes"],
            "metrique": auto["metrique"],
            "modeles": ",".join(auto["modeles"]),
        })

        # Les options « automl__... » sont transmises à FLAML
        modele.fit(
            X_train, y_train,
            automl__task="regression",
            automl__time_budget=ent["temps_automl_secondes"],
            automl__metric=auto["metrique"],
            automl__estimator_list=auto["modeles"],
            automl__seed=42,
            automl__verbose=0,
            automl__mlflow_logging=False,   # <- nouvelle ligne
        )

        flaml = modele.regressor_.named_steps["automl"]
        mlflow.log_param("meilleur_modele", flaml.best_estimator)
        mlflow.log_params({f"cfg_{k}": str(v)
                           for k, v in flaml.best_config.items()})

        pred = modele.predict(X_test)
        metriques = {
            "mae": mean_absolute_error(y_test, pred),
            "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
            "r2": r2_score(y_test, pred),
        }
        mlflow.log_metrics(metriques)
        mlflow.sklearn.log_model(
            sk_model=modele,
            artifact_path="modele",
            serialization_format="cloudpickle",
        )

    os.makedirs("metrics", exist_ok=True)
    with open("metrics/automl.json", "w") as f:
        json.dump(metriques, f, indent=2)
    print("Meilleur modèle :", flaml.best_estimator)
    print(metriques)


if __name__ == "__main__":
    main()