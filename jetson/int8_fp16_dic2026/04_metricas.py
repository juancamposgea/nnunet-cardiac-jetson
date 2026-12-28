"""
Paso 4. Dice por clase y FE por paciente de cada engine nuevo, con EXACTAMENTE el
mismo codigo que las metricas del articulo (calcular_metricas_y_fe.py).

Uso:
    python3 04_metricas.py /mnt/ssd/juan/datos/labelsVal_3D v2_entropy v2_minmax v2_percentil v3_entropy
Salida (por engine):
    metricas_calidad_int8_<tag>.csv, fraccion_eyeccion_int8_<tag>.csv
"""
import sys
import calcular_metricas_y_fe as m

m.LABELS_DIR = sys.argv[1]
for tag in sys.argv[2:]:
    m.procesar_precision(f"int8_{tag}")
