"""Étape 4 : nettoyage des données brutes.

Usage : python src/nettoyer.py
"""
import os
import re

import numpy as np
import pandas as pd
import yaml


def charger_params():
    with open("params.yaml") as f:
        return yaml.safe_load(f)


def kilometrage(texte):
    """'200 000 - 249 999' -> milieu de la tranche."""
    nombres = []
    for morceau in str(texte).split("-"):
        chiffres = re.sub(r"\D", "", morceau)
        if chiffres:
            nombres.append(int(chiffres))
    return np.mean(nombres) if nombres else np.nan


def compter_equipements(texte):
    """Nombre d'équipements dans le texte (séparés par , ; ou |)."""
    morceaux = re.split(r"[,;|]", str(texte))
    return len([m for m in morceaux if m.strip()])


def main():
    params = charger_params()
    net = params["nettoyage"]
    cible = params["donnees"]["colonne_cible"]

    df = pd.read_csv(params["donnees"]["fichier_brut"])
    print("Lignes au départ :", len(df))

    # 1. Doublons et prix manquant
    df = df.drop_duplicates()
    df = df.dropna(subset=[cible])

    # 2. Conversions texte -> nombre
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Mileage"] = df["Mileage"].apply(kilometrage)
    puissance = df["Fiscal Power"].astype(str).str.extract(r"(\d+)")[0]
    df["Fiscal Power"] = pd.to_numeric(puissance)

    # 3. Nouvelles colonnes utiles
    df["age"] = net["annee_reference"] - df["Year"]
    df["nb_equipements"] = df["Equipment"].apply(compter_equipements)

    # 4. Marque et modèle en minuscules (mini / Mini)
    for col in ["Brand", "Model"]:
        df[col] = df[col].astype(str).str.strip().str.lower()

    # 5. Retirer les valeurs aberrantes
    df = df[df[cible].between(net["prix_min"], net["prix_max"])]
    df = df[df["Mileage"] <= net["km_max"]]
    df = df[df["age"].between(0, net["age_max"])]

    # 6. Valeurs manquantes
    colonnes_texte = ["Condition", "Origin", "First Owner", "Sector",
                      "Gearbox", "Fuel", "Location"]
    df[colonnes_texte] = df[colonnes_texte].fillna("Inconnu")
    for col in ["Number of Doors", "Fiscal Power"]:
        df[col] = df[col].fillna(df[col].median())

    # 7. Colonnes remplacées par age et nb_equipements
    df = df.drop(columns=["Year", "Equipment"])

    # 8. Sauvegarde
    chemin = params["donnees"]["fichier_propre"]
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    df.to_csv(chemin, index=False)

    print("Lignes après nettoyage :", len(df))
    print(df[cible].describe())


if __name__ == "__main__":
    main()