import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

import matplotlib.pyplot as plt
import joblib

# Cargar el dataset
df = pd.read_csv('dataset_dos.csv')

# Preprocesamiento
X = df.drop('es_ataque_dos', axis=1)
y = df['es_ataque_dos']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Declaracion y entrenamiento de modelo de GradientBoosting.
modelo = GradientBoostingClassifier(n_estimators=20, random_state=42)
modelo.fit(X_train, y_train)

# Exportar modelo
joblib.dump(modelo, 'modelo_gbc.pkl')
print("Modelo exportado como 'modelo_gbc.pkl'")

y_pred = modelo.predict(X_test)
print(classification_report(y_test, y_pred))

# Matriz de confusión
cm = confusion_matrix(y_test, y_pred)

labels = ['No Ataque', 'Ataque']
df_cm = pd.DataFrame(cm, index=labels, columns=labels)
print("Matriz de confusión:")
print(df_cm.to_string())

# Guardar imagen de la matriz de confusión
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
disp.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
out_path = 'confusion_matrix.png'
plt.gcf().savefig(out_path, bbox_inches='tight')
print(f"Confusion matrix image saved to: {out_path}")
