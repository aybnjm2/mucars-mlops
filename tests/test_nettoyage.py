"""Tests du nettoyage des données (étape 4)."""
import numpy as np
import pandas as pd
import pytest
import yaml

import nettoyer
from nettoyer import kilometrage, lister_equipements


def test_kilometrage_milieu_de_tranche():
    assert kilometrage("200 000 - 249 999") == pytest.approx(224999.5)
    assert kilometrage("0 - 4 999") == pytest.approx(2499.5)


def test_kilometrage_valeur_invalide():
    assert np.isnan(kilometrage("inconnu"))
    assert np.isnan(kilometrage(np.nan))


def test_lister_equipements():
    assert lister_equipements("['Airbags', 'Rear Camera']") == ["Airbags", "Rear Camera"]
    assert lister_equipements("[]") == []


@pytest.fixture
def projet(tmp_path, monkeypatch):
    """Mini projet : params.yaml et un petit fichier brut, dans un dossier temporaire."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    params = {
        "donnees": {"fichier_brut": "data/raw/mucars.csv",
                    "fichier_propre": "data/processed/propre.csv",
                    "colonne_cible": "Price"},
        "nettoyage": {"prix_min": 5000, "prix_max": 2000000, "km_max": 600000,
                      "annee_reference": 2024, "age_max": 40},
    }
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(params))

    base = {"Brand": " Dacia ", "Model": "Sandero", "Year": "2018",
            "Condition": "Good", "Mileage": "90 000 - 99 999", "Gearbox": "Manual",
            "Fiscal Power": "6 CV", "Fuel": "Diesel",
            "Equipment": "['Airbags', 'Rear Camera']", "Number of Doors": 5.0,
            "Origin": "WW in Morocco", "First Owner": "No", "Location": "Casablanca",
            "Sector": "Maarif", "Price": 90000.0}
    lignes = [
        base,
        base,                                                  # doublon exact
        {**base, "Model": "Logan", "Price": np.nan},           # prix manquant
        {**base, "Model": "Clio", "Price": 99999999.0},        # prix aberrant
        {**base, "Model": "Polo", "Origin": np.nan,            # valeurs manquantes
         "Equipment": "[]", "Fiscal Power": "Plus de 41 CV", "Price": 60000.0},
    ]
    pd.DataFrame(lignes).to_csv(tmp_path / "data" / "raw" / "mucars.csv", index=False)
    return tmp_path


def test_nettoyage_complet(projet):
    nettoyer.main()
    df = pd.read_csv(projet / "data" / "processed" / "propre.csv")

    assert len(df) == 2                                  # doublon, prix manquant et aberrant retirés
    assert df["Price"].notna().all()
    assert set(df["Brand"]) == {"dacia"}                 # espaces et majuscules nettoyés
    assert df.loc[df["Model"] == "sandero", "age"].iloc[0] == 6
    assert df.loc[df["Model"] == "sandero", "Mileage"].iloc[0] == pytest.approx(94999.5)
    assert df.loc[df["Model"] == "sandero", "eq_airbags"].iloc[0] == 1
    assert df.loc[df["Model"] == "polo", "eq_airbags"].iloc[0] == 0
    assert df.loc[df["Model"] == "polo", "nb_equipements"].iloc[0] == 0
    assert df.loc[df["Model"] == "polo", "Origin"].iloc[0] == "Inconnu"
    assert df.loc[df["Model"] == "polo", "Fiscal Power"].iloc[0] == 41
    assert "Year" not in df.columns and "Equipment" not in df.columns