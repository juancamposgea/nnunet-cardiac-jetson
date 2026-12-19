"""
Paso T1/T4. Energia por motor con el MISMO codigo de la campana original
(medir_potencia_por_precision.py): reposo de 20 s, 3 volumenes de calentamiento,
ventana de 50 volumenes por motor y pausa de 15 s entre motores.

Uso:
    python3 07_potencia.py medir <carpeta_timing_20> tag1=motor1.engine ...
    python3 07_potencia.py analizar <tegrastats.log>
Salida:
    ventanas_potencia_dic.json, potencia_dic.csv
"""
import sys
import medir_potencia_por_precision as m

if sys.argv[1] == "medir":
    motores = dict(a.split("=", 1) for a in sys.argv[3:])
    m.medir(sys.argv[2], n_volumenes=50, engines=motores, ventanas_out="ventanas_potencia_dic.json")
else:
    m.analizar(sys.argv[2], "ventanas_potencia_dic.json", salida_csv="potencia_dic.csv")
