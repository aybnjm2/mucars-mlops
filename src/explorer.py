"""Exploration rapide du jeu de données brut.

Usage : python src/explorer.py
"""
import pandas as pd
import yaml


def charger_params():
    with open("params.yaml") as f:
        return yaml.safe_load(f)


def main():
    params = charger_params()
    df = pd.read_csv(params["donnees"]["fichier_brut"])

    print("Dimensions :", df.shape)
    print("\nColonnes et types :")
    print(df.dtypes)

    print("\nValeurs manquantes (%) :")
    print((df.isna().mean() * 100).round(1).sort_values(ascending=False))

    print("\nLignes dupliquées :", df.duplicated().sum())

    print("\nStatistiques des colonnes numériques :")
    print(df.describe().T)

    print("\nAperçu :")
    print(df.head())


if __name__ == "__main__":
    main()