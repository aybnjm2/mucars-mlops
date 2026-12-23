# MUCars : prix des voitures d'occasion au Maroc

Projet MLOps sur le jeu de données MUCars-2024 (Mendeley Data, CC BY 4.0).

## Architecture

```
mucars.csv (DVC)
  -> nettoyage -> séparation (train / val / test)
  -> baseline XGBoost et AutoML FLAML (suivis dans MLflow)
  -> promotion du meilleur modèle (registre MLflow)
  -> export -> API FastAPI <- interface Streamlit
  -> surveillance de dérive (Evidently)
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Placer `mucars.csv` dans `data/raw/`.

## Utilisation

```bash
dvc repro
dvc metrics show
python src/promouvoir.py
uvicorn api.main:app
streamlit run interface/app.py
```

## Docker

```bash
python src/exporter_modele.py
docker compose up --build
```

## Tests

```bash
pytest -q
ruff check src api interface tests
```

## Limites

- Les prix sont des prix d'annonce, pas des prix de vente.
- Le modèle couvre les années 1984 à 2024.
- Le stockage DVC distant n'est pas documenté ici.