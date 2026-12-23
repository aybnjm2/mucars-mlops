"""Étape 11 : détection de dérive des données avec Evidently."""
import os
import sys

import pandas as pd
import yaml
from evidently import Report
from evidently.presets import DataDriftPreset


def main():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    surv = params["surveillance"]
    cible = params["donnees"]["colonne_cible"]

    # Référence : les données d'entraînement (sans le prix)
    reference = pd.read_csv("data/processed/train.csv").drop(columns=[cible])
    reference = reference.drop(columns=surv["colonnes_ignorees"])

    if not os.path.exists(surv["fichier_requetes"]):
        print("Aucune requête enregistrée pour le moment.")
        return
    actuel = pd.read_csv(surv["fichier_requetes"])[reference.columns]

    if len(actuel) < surv["min_requetes"]:
        print(f"Seulement {len(actuel)} requêtes (minimum {surv['min_requetes']}) : "
              "trop peu pour conclure.")
        return

    rapport = Report([DataDriftPreset()]).run(actuel, reference)
    os.makedirs("rapports", exist_ok=True)
    rapport.save_html("rapports/derive.html")

    part = rapport.dict()["metrics"][0]["value"]["share"]
    print(f"{len(actuel)} requêtes analysées : {part:.0%} des colonnes ont dérivé.")
    print("Rapport détaillé : rapports/derive.html")

    if part > surv["seuil_derive"]:
                print("DÉRIVE DÉTECTÉE : ajoutez de nouvelles données avec leurs prix dans mucars.csv, "
              "puis « dvc add », « dvc repro » et « python src/promouvoir.py ».")
    sys.exit(1)
    print("Pas de dérive significative.")


if __name__ == "__main__":
    main()