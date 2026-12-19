"""
Paso 1. Genera un conjunto de calibracion INT8 NUEVO y geometricamente correcto.

- Mismos 20 pacientes y mismo instante (t00) que la calibracion original, para que
  la unica diferencia sea la correccion de la geometria.
- Preprocesado identico al del despliegue (inferencia_jetson.py): remuestreo en el
  plano a 1.25 mm con orden 3 y normalizacion z-score del volumen.
- Correccion de cabecera: en 14 de los 20 estudios el espaciado grueso (8-10 mm)
  esta asignado a un eje del plano. Aqui el espaciado del plano se toma siempre de
  los DOS espaciados mas pequenos, y el eje de cortes es el de menos elementos.
- De cada corte se guardan TODOS los parches 320x320 que generaria la ventana
  deslizante en inferencia (mismo relleno y mismos pasos), no un recorte arbitrario.

Uso:
    python3 01_generar_calibracion.py calib_nifti calib_v2_npy
Salida:
    calib_v2_npy/<PACIENTE>_zNNN_pK.npy   (1, 1, 320, 320) float32
    calib_v2_npy_lista.csv                 resumen por paciente
"""
import sys, os, glob, csv
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom

from inferencia_jetson import compute_steps_for_sliding_window, PATCH_SIZE, TILE_STEP_SIZE, TARGET_SPACING_INPLANE


def preprocesar_corregido(data, zooms):
    shape = data.shape
    eje_z = int(np.argmin(shape))
    ejes_inplane = [i for i in range(3) if i != eje_z]
    zooms = [float(z) for z in zooms[:3]]
    cabecera_ok = zooms[eje_z] == max(zooms)
    if cabecera_ok:
        sp_inplane = [zooms[i] for i in ejes_inplane]
    else:
        # cabecera defectuosa: el espaciado grueso (8-10 mm) esta asignado a un eje
        # del plano; los dos espaciados del plano son los dos que NO son el maximo
        eje_grueso = int(np.argmax(zooms))
        sp_inplane = [zooms[i] for i in range(3) if i != eje_grueso]
    factores = [sp_inplane[k] / TARGET_SPACING_INPLANE for k in range(2)]
    data_zyx = np.moveaxis(data, eje_z, 0)
    data_r = zoom(data_zyx, [1.0, factores[0], factores[1]], order=3, mode="nearest")
    data_n = (data_r - data_r.mean()) / (data_r.std() + 1e-8)
    return data_n.astype(np.float32), cabecera_ok, sp_inplane


def parches_de_corte(slice_2d):
    ph, pw = PATCH_SIZE
    h, w = slice_2d.shape
    pad_h, pad_w = max(0, ph - h), max(0, pw - w)
    top, left = pad_h // 2, pad_w // 2
    sp = np.pad(slice_2d, ((top, pad_h - top), (left, pad_w - left)), mode="constant", constant_values=0)
    steps = compute_steps_for_sliding_window(sp.shape, PATCH_SIZE, TILE_STEP_SIZE)
    return [sp[sx:sx + ph, sy:sy + pw] for sx in steps[0] for sy in steps[1]]


def main():
    entrada, salida = sys.argv[1], sys.argv[2]
    if os.path.exists(salida) and os.listdir(salida):
        sys.exit(f"La carpeta {salida} ya existe y no esta vacia: no se sobrescribe.")
    os.makedirs(salida, exist_ok=True)
    filas, total = [], 0
    for ruta in sorted(glob.glob(os.path.join(entrada, "*.nii.gz"))):
        pac = os.path.basename(ruta)[:6]
        img = nib.load(ruta)
        data = img.get_fdata().astype(np.float32)
        data_n, ok, sp = preprocesar_corregido(data, img.header.get_zooms())
        n = 0
        for z in range(data_n.shape[0]):
            for k, p in enumerate(parches_de_corte(data_n[z])):
                np.save(os.path.join(salida, f"{pac}_z{z:03d}_p{k}.npy"), p[None, None].astype(np.float32))
                n += 1
        total += n
        filas.append({"paciente": pac, "shape_original": data.shape,
                      "zooms_cabecera": [round(float(x), 3) for x in img.header.get_zooms()[:3]],
                      "cabecera_ok": ok, "espaciado_plano_usado": [round(x, 3) for x in sp],
                      "shape_remuestreada": data_n.shape, "parches": n})
        print(f"{pac}: cabecera {'ok' if ok else 'CORREGIDA'}, remuestreado {data_n.shape}, {n} parches")
    with open(f"{salida}_lista.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=filas[0].keys()); w.writeheader(); w.writerows(filas)
    print(f"\nTOTAL: {total} parches de {len(filas)} pacientes en {salida}/ (resumen en {salida}_lista.csv)")


if __name__ == "__main__":
    main()
