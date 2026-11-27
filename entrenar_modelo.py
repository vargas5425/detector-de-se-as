import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle

# Cargar datos
df = pd.read_csv("datos_senas.csv")
X = df.drop("letra", axis=1).values
y = df["letra"].values

# Dividir
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Entrenar
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

# Evaluar
y_pred = modelo.predict(X_test)
print(f"Precisión del modelo: {accuracy_score(y_test, y_pred) * 100:.2f}%")

# Guardar
with open("modelo_senas.pkl", "wb") as f:
    pickle.dump(modelo, f)
print("Modelo guardado como modelo_senas.pkl")