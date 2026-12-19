"""
Control positivo del Paso 0 (ejecutado fuera de la Xavier, con los mismos NIfTI).

Aplica a 5 pacientes con cabecera defectuosa el preprocesado del despliegue SIN
corregir la cabecera (cargar_y_preprocesar de inferencia_jetson.py), toma un recorte
central 320x320 de cada corte y calcula el mismo cociente de gradientes que
00_comprobar.py. Sirve para saber que valor da la prueba cuando los cortes SI
estan deformados.

Resultado obtenido: E0J7L9 6.14 | G8K0M3 11.16 | V4W8Z5 13.01 | L2V5Z0 6.69 | I2J6Z6 6.66
"""
import numpy as np
from inferencia_jetson import cargar_y_preprocesar

for p in ["E0J7L9", "G8K0M3", "V4W8Z5", "L2V5Z0", "I2J6Z6"]:
    d, _ = cargar_y_preprocesar(f"calib_nifti/{p}_t00_0000.nii.gz")
    rs = []
    for z in range(d.shape[0]):
        s = d[z]; h, w = s.shape
        ph, pw = max(0, 320 - h), max(0, 320 - w)
        s = np.pad(s, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)))
        H, W = s.shape
        s = s[(H - 320) // 2:(H - 320) // 2 + 320, (W - 320) // 2:(W - 320) // 2 + 320]
        rs.append(np.abs(np.diff(s, axis=1)).mean() / np.abs(np.diff(s, axis=0)).mean())
    print(p, d.shape, round(float(np.median(rs)), 2))
