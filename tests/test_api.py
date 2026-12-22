"""Tests de l'API (étape 8), avec un petit modèle créé pour l'occasion."""
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

import api.main as api_main

COLONNES_TEXTE = ["Brand", "Model", "Condition", "Gearbox", "Fuel",
                  "Origin", "First Owner", "Location", "Sector"]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    dossier = tmp_path_factory.mktemp("api")
    rng = np.random.default_rng(0)
    n = 200
    X = pd.DataFrame({
        "Brand": rng.choice(["dacia", "bmw"], n), "Model": rng.choice(["sandero", "x5"], n),
        "Condition": "Good", "Mileage": rng.integers(0, 300000, n),
        "Gearbox": rng.choice(["Manual", "Automatic"], n),
        "Fiscal Power": rng.integers(4, 12, n), "Fuel": "Diesel", "Number of Doors": 5.0,
        "Origin": "Inconnu", "First Owner": "Inconnu", "Location": "Casablanca",
        "Sector": "Inconnu", "age": rng.integers(0, 20, n), "nb_equipements": 1,
        "eq_airbags": rng.integers(0, 2, n), "eq_abs": rng.integers(0, 2, n),
    })
    y = 150000 * np.exp(-0.06 * X["age"]) + (X["Brand"] == "bmw") * 80000
    encodage = ColumnTransformer(
        [("texte", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
          COLONNES_TEXTE)], remainder="passthrough")
    modele = TransformedTargetRegressor(
        regressor=Pipeline([("encodage", encodage),
                            ("rf", RandomForestRegressor(n_estimators=20, random_state=0))]),
        func=np.log1p, inverse_func=np.expm1).fit(X, y)

    chemin = dossier / "modele"
    mlflow.sklearn.save_model(modele, str(chemin), serialization_format="cloudpickle")
    api_main.URI_MODELE = str(chemin)
    api_main.CHEMIN_LOG = str(dossier / "requetes.csv")
    with TestClient(api_main.app) as c:
        yield c


VOITURE = {"marque": " BMW ", "modele": "X5", "annee": 2018, "kilometrage": 90000,
           "puissance_fiscale": 10, "boite": "Automatic", "carburant": "Diesel",
           "ville": "Casablanca", "equipements": ["Airbags"]}


def test_sante(client):
    assert client.get("/sante").json() == {"statut": "ok"}


def test_prediction_valide(client):
    reponse = client.post("/predire", json=VOITURE)
    assert reponse.status_code == 200
    assert reponse.json()["prix_estime_mad"] > 0


def test_bmw_plus_chere_que_dacia(client):
    bmw = client.post("/predire", json=VOITURE).json()["prix_estime_mad"]
    dacia = client.post("/predire", json={**VOITURE, "marque": "dacia", "modele": "sandero"})
    assert bmw > dacia.json()["prix_estime_mad"]


@pytest.mark.parametrize("champ, valeur", [("annee", 1900), ("kilometrage", -5),
                                           ("puissance_fiscale", 0)])
def test_entree_invalide(client, champ, valeur):
    assert client.post("/predire", json={**VOITURE, champ: valeur}).status_code == 422


def test_requete_enregistree(client):
    client.post("/predire", json=VOITURE)
    trace = pd.read_csv(api_main.CHEMIN_LOG)
    assert len(trace) >= 1
    assert {"prix_predit", "date", "Brand"} <= set(trace.columns)
    assert trace["Brand"].iloc[0] == "bmw"