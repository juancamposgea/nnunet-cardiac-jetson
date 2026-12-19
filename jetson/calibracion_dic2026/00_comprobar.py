"""
Paso 0. Comprueba si los cortes de calibracion INT8 estan deformados.

Para cada paciente calcula el cociente entre la variacion horizontal y la vertical
de sus parches (media de |dI/dx| / media de |dI/dy|). En un corte de resonancia
normal sale del orden de 1; si el corte se estiro 6-8 veces en horizontal, sale
muy por debajo (aprox. 0.1-0.4).

Uso:
    python3 00_comprobar.py calibracion_int8_npy
"""
import sys, glob, os, collections
import numpy as np

carpeta = sys.argv[1] if len(sys.argv) > 1 else "calibracion_int8_npy"
r = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(carpeta, "*.npy"))):
    a = np.load(f).reshape(-1, 320, 320)[0]
    gx = np.abs(np.diff(a, axis=1)).mean()
    gy = np.abs(np.diff(a, axis=0)).mean()
    r[os.path.basename(f)[:6]].append(gx / gy if gy > 0 else np.nan)

print(f"Carpeta: {carpeta}  ({sum(len(v) for v in r.values())} parches)")
print(f"{'paciente':10s} {'parches':>8s} {'cociente x/y (mediana)':>24s}")
for p, v in r.items():
    print(f"{p:10s} {len(v):8d} {np.nanmedian(v):24.2f}")
