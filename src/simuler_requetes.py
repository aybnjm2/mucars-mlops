"""Envoie des requêtes à l'API pour simuler du trafic.

Usage : python src/simuler_requetes.py 100          (trafic normal)
        python src/simuler_requetes.py 100 derive   (voitures récentes seulement)
"""
import sys

import pandas as pd
import requests

URL = "http://localhost:8000/predire"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    derive = len(sys.argv) > 2 and sys.argv[2] == "derive"

    df = pd.read_csv("data/processed/test.csv")
    if derive:
        df = df[df["age"] <= 2]
    colonnes_eq = [c for c in df.columns if c.startswith("eq_")]

    acceptees = 0
    for _, r in df.sample(n, random_state=0, replace=len(df) < n).iterrows():
        voiture = {
            "marque": str(r["Brand"]), "modele": str(r["Model"]),
            "annee": int(2024 - r["age"]), "kilometrage": float(r["Mileage"]),
            "puissance_fiscale": float(r["Fiscal Power"]),
            "boite": str(r["Gearbox"]), "carburant": str(r["Fuel"]),
            "ville": str(r["Location"]), "etat": str(r["Condition"]),
            "origine": str(r["Origin"]), "premiere_main": str(r["First Owner"]),
            "quartier": str(r["Sector"]), "nb_portes": float(r["Number of Doors"]),
            "equipements": [c[3:].replace("_", " ") for c in colonnes_eq if r[c] == 1],
        }
        acceptees += requests.post(URL, json=voiture, timeout=30).status_code == 200
    print(f"{acceptees}/{n} requêtes acceptées")


if __name__ == "__main__":
    main()