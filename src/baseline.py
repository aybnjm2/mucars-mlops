"""Étape 5b : modèle de base (XGBoost) suivi avec MLflow."""
import json
import os

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBRegressor

COLONNES_TEXTE = ["Brand", "Model", "Condition", "Gearbox", "Fuel",
                  "Origin", "First Owner", "Location", "Sector"]


def main():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    cible = params["donnees"]["colonne_cible"]
    ent = params["entrainement"]

    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")
    X_train, y_train = train.drop(columns=[cible]), train[cible]
    X_test, y_test = test.drop(columns=[cible]), test[cible]

    # Le texte devient des nombres ; les valeurs inconnues reçoivent -1
    encodage = ColumnTransformer(
        [("texte", OrdinalEncoder(handle_unknown="use_encoded_value",
                                  unknown_value=-1), COLONNES_TEXTE)],
        remainder="passthrough",
    )
    pipeline = Pipeline([
        ("encodage", encodage),
        ("xgboost", XGBRegressor(**params["baseline"], random_state=42)),
    ])
    # Apprentissage sur log(prix), prédictions rendues en dirhams
    modele = TransformedTargetRegressor(
        regressor=pipeline, func=np.log1p, inverse_func=np.expm1
    )

    mlflow.set_tracking_uri(ent["mlflow_uri"])
    mlflow.set_experiment(ent["experience_mlflow"])

    with mlflow.start_run(run_name="baseline-xgboost"):
        mlflow.log_params(params["baseline"])

        modele.fit(X_train, y_train)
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
            skops_trusted_types=[
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBRegressor"
            ]
        )

    # Fichier lu par « dvc metrics show »
    os.makedirs("metrics", exist_ok=True)
    with open("metrics/baseline.json", "w") as f:
        json.dump(metriques, f, indent=2)
    print(metriques)


if __name__ == "__main__":
    main()