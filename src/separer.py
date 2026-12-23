"""Étape 5a : séparation en entraînement, validation et test.

La place d'une ligne dépend de son contenu (hachage) : quand on ajoute
de nouvelles données, les anciennes lignes restent dans le même jeu.
"""
import pandas as pd
import yaml

CLES = ["Brand", "Model", "Location", "age", "Mileage", "Price"]


def position(df):
    """Un nombre stable entre 0 et 99 pour chaque ligne."""
    cles = df[CLES].copy()
    for col in ["age", "Mileage", "Price"]:
        cles[col] = cles[col].astype(float)  # 6 et 6.0 doivent donner le même hachage
    return pd.util.hash_pandas_object(cles.astype(str), index=False) % 100


def main():
    with open("params.yaml") as f:
        sep = yaml.safe_load(f)["separation"]
    df = pd.read_csv("data/processed/propre.csv")

    pos = position(df)
    fin_test = sep["taille_test"] * 100
    fin_val = fin_test + sep["taille_validation"] * 100

    jeux = {
        "test": df[pos < fin_test],
        "val": df[(pos >= fin_test) & (pos < fin_val)],
        "train": df[pos >= fin_val],
    }
    for nom, jeu in jeux.items():
        jeu.to_csv(f"data/processed/{nom}.csv", index=False)
        print(nom, ":", jeu.shape)


if __name__ == "__main__":
    main()