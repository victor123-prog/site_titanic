import pandas as pd
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.neighbors import KNeighborsClassifier
import os

# ─────────────────────────────────────────
# 1. Chargement et préparation des données
# ─────────────────────────────────────────
data = pd.read_excel('titanic3.xls')
data = data[['survived', 'pclass', 'sex', 'age']]
data.dropna(axis=0, inplace=True)
data['sex'] = data['sex'].map({'male': 1, 'female': 0})

X = data[['pclass', 'age', 'sex']]
y = data['survived']

# ─────────────────────────────────────────
# 2. Entraînement du modèle KNN
# ─────────────────────────────────────────
model = KNeighborsClassifier(n_neighbors=100)
model.fit(X, y)
print(f"Modèle entraîné — Score : {model.score(X, y):.2%}")

# ─────────────────────────────────────────
# 3. Application FastAPI
# ─────────────────────────────────────────
app = FastAPI(title="Titanic Survival Predictor")

# Servir les fichiers statiques (image, audio)
# (le dossier courant contient téléchargement.jpeg et titanic.mp3)
app.mount("/static", StaticFiles(directory="."), name="static")

# ─────────────────────────────────────────
# 4. Modèle de données pour la requête
# ─────────────────────────────────────────
class PassagerData(BaseModel):
    pclass: int   # 1, 2 ou 3
    age: float   # âge en années
    sex: int   # 1 = homme, 0 = femme

# ─────────────────────────────────────────
# 5. Lecture de l'interface HTML
# ─────────────────────────────────────────
def lire_html():
    chemin = os.path.join(os.path.dirname(__file__), "interface.html")
    with open(chemin, "r", encoding="utf-8") as f:
        return f.read()

# ─────────────────────────────────────────
# 6. Routes
# ─────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def formulaire():
    return lire_html()

@app.post("/predict")
def predict(passager: PassagerData):
    x = np.array([passager.pclass, passager.age, passager.sex]).reshape(1, 3)
    resultat = model.predict(x)
    if resultat[0] == 1:
        return {"survived": True,  "message": "Vous pouvez survivre"}
    else:
        return {"survived": False, "message": "Vous ne pouvez pas survivre"}