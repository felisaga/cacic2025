import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

from sklearn.linear_model import LogisticRegression
import joblib

# Cargar el dataset
df = pd.read_csv('dataset_dos.csv')

# Preprocesamiento
X = df.drop('es_ataque_dos', axis=1)
y = df['es_ataque_dos']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# Entrenar modelo
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

# Exportar modelo
joblib.dump(modelo, 'modelo_rfs.pkl')
print("Modelo exportado como 'modelo_rfs.pkl'")

y_pred = modelo.predict(X_test)
print(classification_report(y_test, y_pred))