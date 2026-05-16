import matplotlib.pyplot as plt
import numpy as np

# Datos manuales para probar
esperanza_vida = np.array([2066,564,2584,604,1009,737,1429,
                           852,1137,520,1560,701,605,1379,
                           497,2778,1429,582,454,3032])

# Crear el histograma
plt.figure(figsize=(8, 6))
plt.hist(esperanza_vida, bins='sturges', color='purple', edgecolor='black')
plt.title("Prueba de Histograma")
plt.xlabel("Esperanza de Vida")
plt.ylabel("Frecuencia")

# FORZAR MOSTRAR: Esto debería abrir una ventana emergente
plt.show(block=True)