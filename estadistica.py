import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# EJERCICIO 1: Análisis de Frecuencias
# ==========================================

respuestas = ['De Acuerdo', 'En Desacuerdo', 'De Acuerdo', 'De Acuerdo',
              'En Desacuerdo', 'Indeciso', 'De Acuerdo','En Desacuerdo',
              'De Acuerdo','En Desacuerdo','De Acuerdo', 'En Desacuerdo',
              'En Desacuerdo','En Desacuerdo','Indeciso', 'De Acuerdo',
              'De Acuerdo','Muy de Acuerdo', 'Indeciso','Muy en Desacuerdo',
              'Indeciso','Indeciso','Indeciso','Indeciso','Muy de Acuerdo',
              'Indeciso','Muy en Desacuerdo','De Acuerdo','En Desacuerdo',
              'En Desacuerdo']

# 1. Crear tabla de frecuencias
df_resp = pd.Series(respuestas).value_counts().sort_index().to_frame(name='FO') # Frec. Absoluta
df_resp['FR'] = pd.Series(respuestas).value_counts(normalize=True).sort_index() # Frec. Relativa
df_resp['FR100'] = df_resp['FR'] * 100                                        # Frec. Porcentual
df_resp['FRc100'] = df_resp['FR'].cumsum() * 100                              # Porc. Acumulado

print("Ejercicio 1 - Tabla de Frecuencias:")
print(df_resp)

# Exportar a CSV
df_resp.to_csv("Ejercicio1_python.csv")

# 2. Gráficos
plt.style.use('ggplot')

# Pie Chart
plt.figure(figsize=(8, 6))
plt.pie(df_resp['FO'], labels=df_resp.index, autopct='%1.1f%%', startangle=140)
plt.title("Distribución de Conformidad (Torta)")
plt.show()

# Bar Chart
plt.figure(figsize=(10, 6))
df_resp['FO'].plot(kind='bar', color=['royalblue', 'seagreen', 'purple', 'grey', 'yellow'])
plt.title("Frecuencia de Respuestas (Barras)")
plt.xlabel("Categoría")
plt.ylabel("Frecuencia")
plt.xticks(rotation=45)
plt.show()


# ==========================================
# EJERCICIO 2: Carga de CSV y Estadísticas
# ==========================================

# Cargar datos (asegúrate de que los archivos estén en la misma carpeta)
try:
    datos2 = pd.read_csv('Ejercicio2_crudo.csv')
    
    print("\nEjercicio 2 - Estadísticas:")
    print(f"Rango: {datos2['Tiempo'].min()} - {datos2['Tiempo'].max()}")
    print(f"Media: {datos2['Tiempo'].mean():.2f}")
    print(f"Mediana: {datos2['Tiempo'].median()}")
    
    # MAD (Desviación Absoluta Mediana) similar a R
    mad_val = (datos2['Tiempo'] - datos2['Tiempo'].median()).abs().median()
    print(f"MAD corregida: {mad_val * 0.674:.3f}")

    # Histograma
    plt.figure(figsize=(8, 6))
    plt.hist(datos2['Tiempo'], color='purple', bins='sturges', edgecolor='black')
    plt.title("Histograma de Tiempo - Método Sturges")
    plt.xlabel("Tiempo")
    plt.show()
except FileNotFoundError:
    print("\nArchivo Ejercicio2_crudo.csv no encontrado.")


# ==========================================
# EJERCICIO 3: Medias de Dispersión y Forma
# ==========================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Datos del ejercicio (Rentabilidad Diaria / Esperanza de Vida)
esperanza_vida = np.array([3.79, 2.99, 2.77, 2.91, 3.10, 1.84, 2.52, 3.22, 3.14, 2.45, 2.14, 2.67, 2.52, 2.71, 2.75, 3.57, 3.85, 3.36, 2.05, 2.89, 2.83, 3.13, 2.44, 2.10, 3.71])

# --- 1. MEDIDAS DE TENDENCIA CENTRAL ---
n = len(esperanza_vida)
mean_ev = np.mean(esperanza_vida)
mediana = np.median(esperanza_vida)
moda = stats.mode(esperanza_vida, keepdims=True).mode[0]

# --- 2. MEDIDAS DE POSICIÓN (Cuartiles) ---
q1 = np.percentile(esperanza_vida, 25)
q3 = np.percentile(esperanza_vida, 75)
minimo = np.min(esperanza_vida)
maximo = np.max(esperanza_vida)

# --- 3. MEDIDAS DE DISPERSIÓN ---
sd_ev = np.std(esperanza_vida, ddof=1) 
varianza = np.var(esperanza_vida, ddof=1)
rango = maximo - minimo
ric = q3 - q1  
cv = (sd_ev / mean_ev) * 100 

# --- 4. IDENTIFICACIÓN DE OUTLIERS (Criterio de Tukey) ---
limite_inferior = q1 - 1.5 * ric
limite_superior = q3 + 1.5 * ric
outliers = esperanza_vida[(esperanza_vida < limite_inferior) | (esperanza_vida > limite_superior)]

# --- 5. FORMA DE LA DISTRIBUCIÓN ---
m3 = np.sum((esperanza_vida - mean_ev)**3) / n
asimetria = m3 / (sd_ev**3)

# --- 6. REGLA EMPÍRICA ---
dentro_1_sd = ((esperanza_vida >= mean_ev - sd_ev) & (esperanza_vida <= mean_ev + sd_ev)).sum() / n * 100

print(f"--- RESULTADOS TEÓRICOS ---")
print(f"1. Centralización: Media={mean_ev:.2f}, Mediana={mediana:.2f}, Moda={moda:.2f}")
print(f"2. Posición: Q1={q1:.2f}, Q3={q3:.2f}")
print(f"3. Dispersión: DE={sd_ev:.2f}, Varianza={varianza:.2f}, RIC={ric:.2f}, CV={cv:.2f}%")
print(f"4. Límites de Outliers: [{limite_inferior:.2f} ; {limite_superior:.2f}]")
print(f"   ¿Hay Outliers?: {'Sí' if len(outliers)>0 else 'No'} ({outliers})")
print(f"5. Forma: Asimetría de Fisher={asimetria:.4f}")
print(f"6. Regla Empírica: {dentro_1_sd:.2f}% de datos están a ±1 Desvío Estándar")

# --- VISUALIZACIÓN COMBINADA (Boxplot e Histograma) ---
# Creamos una figura con dos subgráficos alineados verticalmente
fig, (ax_box, ax_hist) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, 
                                       gridspec_kw={"height_ratios": (0.3, 0.7)})

# 1. Gráfico de Caja (Boxplot) en la parte superior
sns.boxplot(x=esperanza_vida, color='lightgreen', ax=ax_box, whis=1.5)
ax_box.set_title("Análisis Exploratorio Unidimensional")
ax_box.set(xlabel='')  # Quitamos el eje X temporalmente para que no se superponga
ax_box.grid(axis='x', linestyle='--', alpha=0.5)

# 2. Histograma en la parte inferior
# Usamos bins='sturges' por ser el estándar por defecto que calcula R
ax_hist.hist(esperanza_vida, bins='sturges', color='violet', edgecolor='black', alpha=0.8)
ax_hist.set_ylabel("Frecuencia Absoluta")
ax_hist.set_xlabel("Valores (Esperanza de Vida / Rentabilidad)")
ax_hist.grid(axis='y', linestyle='--', alpha=0.5)
ax_hist.grid(axis='x', linestyle='--', alpha=0.5)

# Añadimos líneas verticales informativas en el histograma
ax_hist.axvline(mean_ev, color='red', linestyle='--', linewidth=2, label=f'Media ({mean_ev:.2f})')
ax_hist.axvline(mediana, color='blue', linestyle='-.', linewidth=2, label=f'Mediana ({mediana:.2f})')
ax_hist.legend()

# Ajuste estético final
plt.tight_layout()
plt.show()