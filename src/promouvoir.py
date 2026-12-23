"""Étape 7 : promouvoir le meilleur modèle en production.

Tous les modèles (nouveaux et production) sont notés sur le même val.csv.
Le test.csv ne sert pas au choix : il donne le score final.
"""
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow import MlflowClient
from sklearn.metrics import mean_absolute_error

NOM_MODELE = "mucars-prix-modele"
ALIAS = "production"
CANDIDATS = ["baseline-xgboost", "automl-flaml"]


def calculer_mae(modele, df, cible):
    return mean_absolute_error(df[cible], modele.predict(df.drop(columns=[cible])))


def main():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    ent = params["entrainement"]
    cible = params["donnees"]["colonne_cible"]
    val = pd.read_csv("data/processed/val.csv")
    test = pd.read_csv("data/processed/test.csv")

    mlflow.set_tracking_uri(ent["mlflow_uri"])
    client = MlflowClient()
    experience = client.get_experiment_by_name(ent["experience_mlflow"])

    # 1. Noter le dernier run réussi de chaque candidat
    resultats = []
    for nom in CANDIDATS:
        runs = client.search_runs(
            [experience.experiment_id],
            filter_string=f"attributes.run_name = '{nom}' and attributes.status = 'FINISHED'",
            order_by=["attributes.start_time DESC"],
            max_results=1,
        )
        if not runs:
            continue
        uri = f"runs:/{runs[0].info.run_id}/modele"
        modele = mlflow.sklearn.load_model(uri)
        mae = calculer_mae(modele, val, cible)
        print(f"{nom} : MAE validation = {mae:,.0f}")
        resultats.append((mae, nom, uri, modele))

    if not resultats:
        raise SystemExit("Aucun run trouvé : lancez d'abord « dvc repro ».")
    mae, nom, uri, modele = min(resultats, key=lambda r: r[0])

    # 2. Noter le modèle en production sur les mêmes données
    modele_en_prod = any(
        ALIAS in m.aliases for m in client.search_registered_models(f"name = '{NOM_MODELE}'")
    )
    if modele_en_prod:
        actuel = mlflow.sklearn.load_model(f"models:/{NOM_MODELE}@{ALIAS}")
        mae_actuelle = calculer_mae(actuel, val, cible)
        print(f"production : MAE validation = {mae_actuelle:,.0f}")
        if mae >= mae_actuelle:
            print("Pas mieux que la production : rien ne change.")
            return

    # 3. Enregistrer et promouvoir
    version = mlflow.register_model(uri, NOM_MODELE).version
    client.set_registered_model_alias(NOM_MODELE, ALIAS, version)
    print(f"{nom} promu en production (version {version}).")
    print(f"Score final sur le test : MAE = {calculer_mae(modele, test, cible):,.0f}")


if __name__ == "__main__":
    main()