import pandas as pd
import numpy as np

# Semilla para reproducibilidad
np.random.seed(42)

# Número de registros
n = 10000

# Generar características
duracion = np.random.exponential(scale=1.5, size=n) # duración en segundos
bytes_enviados = np.random.normal(loc=500, scale=200, size=n).clip(min=0)
bytes_recibidos = np.random.normal(loc=300, scale=100, size=n).clip(min=0)
paquetes = np.random.poisson(lam=20, size=n)

# Etiqueta: 0 = normal, 1 = ataque DoS
etiqueta = np.random.choice([0, 1], size=n, p=[0.7, 0.3]) # 30% ataques

# Ajustar características para ataques
bytes_enviados[etiqueta == 1] *= np.random.uniform(2, 5, size=(etiqueta == 1).sum())
bytes_recibidos[etiqueta == 1] *= np.random.uniform(0.1, 0.5, size=(etiqueta == 1).sum())
paquetes[etiqueta == 1] *= np.random.randint(2, 6, size=(etiqueta == 1).sum())

# Crear DataFrame
df = pd.DataFrame({
    'duracion': duracion,
    'bytes_enviados': bytes_enviados,
    'bytes_recibidos': bytes_recibidos,
    'paquetes': paquetes,
    'es_ataque_dos': etiqueta
})

# Mostrar los primeros registros
print(df.head())

# Guardar como CSV
df.to_csv('dataset_dos.csv', index=False)