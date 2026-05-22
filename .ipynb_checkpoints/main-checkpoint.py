import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
data = pd.read_excel('titanic3.xls')

data=data[['survived','pclass','sex','age']]
y =  data['survived']
x = data.drop('survived',axis = 1)
    
from sklearn.neighbors import KNeighborsClassifier
data = pd.read_excel('titanic3.xls')
data = data[['survived','pclass','sex','age']]
data.dropna(axis = 0 , inplace = True)
    
model = KNeighborsClassifier(n_neighbors = 100)
model.fit(x,y)
model.score(x,y)
    
def survie(model, pclass,age,sex):
    x=np.array([pclass,age,sex]).reshape(1,3)
    return model.predict(x)


from fastapi import  FastAPI
from mon_package.calcul import 
app = FastAPI()
@app.get("/")
def root():
    return { "message": "Bonjour"}

@app.post("/predict")
def predict():
    age=input('entrez votre age ')
    pclass = input("entrez votre classe")
    sex = input('votre sex : - 1 pour male et 0 pour female ')
    survi = survie(model,age,pclass,sex)
    if survi[0] = 1 :
        return {"message" : "vous pouvez survivre"}
    else:
        return {"message" : "vous ne pouvez pas survivre"}