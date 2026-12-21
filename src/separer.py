"""Étape 5a : séparation en jeu d'entraînement et jeu de test."""
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def main():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)

    df = pd.read_csv(params["donnees"]["fichier_propre"])
    sep = params["separation"]

    train, test = train_test_split(
        df, test_size=sep["taille_test"], random_state=sep["graine"]
    )
    train.to_csv("data/processed/train.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)
    print("train :", train.shape, "| test :", test.shape)


if __name__ == "__main__":
    main()