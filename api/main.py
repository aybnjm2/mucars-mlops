"""Étape 8 : API de prédiction du prix d'une voiture d'occasion."""
import os
import re
from contextlib import asynccontextmanager
from datetime import datetime

import mlflow
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

URI_MLFLOW = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
URI_MODELE = os.getenv("MODELE_URI", "models:/mucars-prix-modele@production")
ANNEE_REFERENCE = 2024  # meme valeur que dans params.yaml
CHEMIN_LOG = os.getenv("CHEMIN_LOG", "data/production/requetes.csv")

etat = {}


@asynccontextmanager
async def demarrage(app: FastAPI):
    """Charge le modèle de production une seule fois, au démarrage."""
    mlflow.set_tracking_uri(URI_MLFLOW)
    etat["modele"] = mlflow.sklearn.load_model(URI_MODELE)
    etat["colonnes"] = list(etat["modele"].feature_names_in_)
    yield

def enregistrer(X, prix):
    """Ajoute la requête reçue au fichier de suivi (utilisé par la surveillance)."""
    os.makedirs(os.path.dirname(CHEMIN_LOG), exist_ok=True)
    trace = X.assign(prix_predit=prix, date=datetime.now().isoformat(timespec="seconds"))
    trace.to_csv(CHEMIN_LOG, mode="a", header=not os.path.exists(CHEMIN_LOG), index=False)

app = FastAPI(title="MUCars : prix des voitures d'occasion", lifespan=demarrage)


class Voiture(BaseModel):
    marque: str
    modele: str
    annee: int = Field(ge=1980, le=2025)
    kilometrage: float = Field(ge=0, le=600000)
    puissance_fiscale: float = Field(ge=1, le=50)
    boite: str
    carburant: str
    ville: str
    nb_portes: float = 5
    etat: str = "Inconnu"
    origine: str = "Inconnu"
    premiere_main: str = "Inconnu"
    quartier: str = "Inconnu"
    equipements: list[str] = []


@app.get("/sante")
def sante():
    return {"statut": "ok"}


@app.post("/predire")
def predire(v: Voiture):
    # Mêmes transformations que src/nettoyer.py
    ligne = {
        "Brand": v.marque.strip().lower(),
        "Model": v.modele.strip().lower(),
        "Condition": v.etat,
        "Mileage": v.kilometrage,
        "Gearbox": v.boite,
        "Fiscal Power": v.puissance_fiscale,
        "Fuel": v.carburant,
        "Number of Doors": v.nb_portes,
        "Origin": v.origine,
        "First Owner": v.premiere_main,
        "Location": v.ville,
        "Sector": v.quartier,
        "age": ANNEE_REFERENCE - v.annee,
        "nb_equipements": len(v.equipements),
    }
    choisis = {"eq_" + re.sub(r"\W+", "_", e.lower()) for e in v.equipements}
    for col in etat["colonnes"]:
        if col.startswith("eq_"):
            ligne[col] = int(col in choisis)

    X = pd.DataFrame([ligne])[etat["colonnes"]]
    prix = float(etat["modele"].predict(X)[0])
    enregistrer(X, prix)
    return {"prix_estime_mad": round(prix, -2)}
