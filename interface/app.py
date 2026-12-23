"""Étape 9 : interface web (Streamlit) qui appelle l'API."""
import os

import pandas as pd
import requests
import streamlit as st

URL_API = os.getenv("URL_API", "http://localhost:8000")

st.set_page_config(page_title="Prix voiture d'occasion", page_icon="🚗")


@st.cache_data
def charger_donnees():
    return pd.read_csv("data/processed/propre.csv")


df = charger_donnees()
equipements_dispo = [c[3:].replace("_", " ") for c in df.columns if c.startswith("eq_")]

st.title("Estimation du prix d'une voiture d'occasion")
st.caption("Modèle entraîné sur MUCars-2024 (annonces marocaines)")

col1, col2 = st.columns(2)
with col1:
    marque = st.selectbox("Marque", sorted(df["Brand"].unique()))
    modele = st.selectbox("Modèle", sorted(df[df["Brand"] == marque]["Model"].unique()))
    annee = st.number_input("Année", 1984, 2024, 2018)
    kilometrage = st.number_input("Kilométrage (km)", 0, 600000, 90000, step=5000)
    puissance = st.number_input("Puissance fiscale (CV)", 1, 50, 6)
with col2:
    boite = st.selectbox("Boîte de vitesses", sorted(df["Gearbox"].unique()))
    carburant = st.selectbox("Carburant", sorted(df["Fuel"].unique()))
    etat = st.selectbox("État", sorted(df["Condition"].unique()))
    ville = st.selectbox("Ville", sorted(df["Location"].unique()))
    premiere_main = st.selectbox("Première main", sorted(df["First Owner"].unique()))
    origine = st.selectbox("Origine", sorted(df["Origin"].unique()))

equipements = st.multiselect("Équipements", equipements_dispo)

if st.button("Estimer le prix", type="primary"):
    voiture = {
        "marque": marque, "modele": modele, "annee": int(annee),
        "kilometrage": float(kilometrage), "puissance_fiscale": float(puissance),
        "boite": boite, "carburant": carburant, "ville": ville, "etat": etat,
        "premiere_main": premiere_main, "origine": origine,
        "equipements": equipements,
    }
    try:
        reponse = requests.post(f"{URL_API}/predire", json=voiture, timeout=30)
        reponse.raise_for_status()
        prix = reponse.json()["prix_estime_mad"]
        st.metric("Prix estimé", f"{prix:,.0f} MAD".replace(",", " "))
    except requests.RequestException:
        st.error("API injoignable. Lancez-la avec : uvicorn api.main:app")