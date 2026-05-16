import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --- FUNCIÓN GENERAL PARA TABLAS DE FRECUENCIA ---
def generar_tabla_frecuencias(datos, nombre_variable="Variable"):
    """Crea una tabla completa de frecuencias para datos cualitativos o discretos."""
    serie = pd.Series(datos)
    df = serie.value_counts().sort_index().to_frame(name='Frec. Absoluta (FO)')
    df['Frec. Relativa (FR)'] = serie.value_counts(normalize=True).sort_index()
    df['Frec. Porcentual (%)'] = df['Frec. Relativa (FR)'] * 100
    df['Porc. Acumulado (%)'] = df['Frec. Relativa (FR)'].cumsum() * 100
    return df

# --- FUNCIÓN GENERAL PARA ANÁLISIS NUMÉRICO Y GRÁFICOS ---
def analisis_estadistico_completo(datos, titulo="Variable"):
    """Calcula estadísticas descriptivas y genera histograma + boxplot."""
    datos = np.array(datos)
    
    # Cálculos
    stats = {
        "Media": np.mean(datos),
        "Mediana": np.median(datos),
        "Desvío Estándar": np.std(datos, ddof=1),
        "Mínimo": np.min(datos),
        "Máximo": np.max(datos),
        "CV (%)": (np.std(datos, ddof=1) / np.mean(datos)) * 100
    }
    
    # Imprimir resultados
    print(f"\n--- Análisis de: {titulo} ---")
    for k, v in stats.items():
        print(f"{k}: {v:.2f}")

    # Gráficos en una sola figura
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Histograma
    ax1.hist(datos, bins='sturges', color='skyblue', edgecolor='black')
    ax1.set_title(f"Histograma de {titulo}")
    
    # Boxplot
    sns.boxplot(y=datos, ax=ax2, color='lightgreen')
    ax2.set_title(f"Boxplot de {titulo}")
    
    plt.tight_layout()
    plt.show()

# ==========================================
# EJEMPLO DE USO (Aquí es donde cambias tus datos)
# ==========================================

# Caso A: Una lista de palabras (Cualitativo)
mis_datos_nuevos = ['A', 'A', 'B', 'C', 'A', 'B'] 
tabla = generar_tabla_frecuencias(mis_datos_nuevos)
print(tabla)

# Caso B: Cargar cualquier CSV
# Supongamos que tu nuevo archivo se llama "MisDatos.csv" 
# y la columna que quieres analizar es la primera (index 0)
try:
    df_csv = pd.read_csv('Ejercicio3.csv') 
    columna_datos = df_csv.iloc[:, 0] # .iloc[:, 0] toma la primera columna sin importar el nombre
    analis_estadistico_completo(columna_datos, titulo="Esperanza de Vida")
except Exception as e:
    print(f"Error al cargar: {e}")