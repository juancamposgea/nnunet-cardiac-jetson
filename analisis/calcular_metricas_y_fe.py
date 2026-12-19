"""
Calcula, para cada precision (FP32/FP16/INT8):
  1) Dice y AVD por clase (VI, MYO, VD), comparando predicciones vs labels reales
  2) Fraccion de Eyeccion (FE) por paciente, comparando la calculada por la IA
     con la calculada a partir del ground truth medico

Requiere que segmentar_test_completo.py ya haya terminado (o al menos una
precision), generando segmentaciones_fp32/, segmentaciones_fp16/, segmentaciones_int8/

Uso:
    python3 calcular_metricas_y_fe.py
"""

import os
import glob
import csv
import numpy as np
import nibabel as nib
from collections import defaultdict

PRECISIONES = ["fp32", "fp16", "int8"]
LABELS_DIR = "labelsVal_3D"


def calcular_dice(pred, gt, clase):
    pred_bin = (pred == clase)
    gt_bin = (gt == clase)
    interseccion = np.sum(pred_bin & gt_bin)
    suma = np.sum(pred_bin) + np.sum(gt_bin)
    if suma == 0:
        return np.nan
    return (2.0 * interseccion) / suma


def procesar_precision(precision):
    carpeta_pred = f"segmentaciones_{precision}"
    archivos_pred = sorted(glob.glob(os.path.join(carpeta_pred, "*.nii.gz")))
    print(f"\n[{precision}] {len(archivos_pred)} predicciones encontradas")

    if not archivos_pred:
        print(f"[{precision}] No hay predicciones, se omite.")
        return

    # --- 1) METRICAS DE CALIDAD POR VOLUMEN ---
    filas_calidad = []
    volumenes_por_paciente_ia = defaultdict(list)   # paciente -> [(frame, vol_vi_ml)]
    volumenes_por_paciente_medico = defaultdict(list)

    for ruta_pred in archivos_pred:
        case_id = os.path.basename(ruta_pred).replace(".nii.gz", "")
        paciente_id = case_id.split("_t")[0]
        frame_id = case_id.split("_t")[1] if "_t" in case_id else "00"

        ruta_label = os.path.join(LABELS_DIR, f"{case_id}.nii.gz")
        if not os.path.exists(ruta_label):
            continue

        img_pred = nib.load(ruta_pred)
        pred = np.round(img_pred.get_fdata()).astype(int)
        gt = np.round(nib.load(ruta_label).get_fdata()).astype(int)

        zooms = img_pred.header.get_zooms()
        vox_vol_mm3 = zooms[0] * zooms[1] * zooms[2]

        vol_vi_ia_ml = (np.sum(pred == 1) * vox_vol_mm3) / 1000
        volumenes_por_paciente_ia[paciente_id].append(vol_vi_ia_ml)

        # SOLO calculamos Dice/AVD sobre frames con anotacion medica REAL
        # (la mayoria de los 848 frames no tienen etiqueta, solo ~2 por paciente si)
        if np.sum(gt) == 0:
            continue

        vol_vi_medico_ml = (np.sum(gt == 1) * vox_vol_mm3) / 1000

        dice_vi = calcular_dice(pred, gt, 1)
        dice_myo = calcular_dice(pred, gt, 2)
        dice_vd = calcular_dice(pred, gt, 3)

        filas_calidad.append({
            "precision": precision, "paciente": paciente_id, "frame": frame_id,
            "dice_VI": dice_vi, "dice_MYO": dice_myo, "dice_VD": dice_vd,
            "vol_VI_IA_ml": round(vol_vi_ia_ml, 2),
            "vol_VI_medico_ml": round(vol_vi_medico_ml, 2),
        })

        volumenes_por_paciente_medico[paciente_id].append(vol_vi_medico_ml)

    # Guardar CSV de calidad
    with open(f"metricas_calidad_{precision}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=filas_calidad[0].keys())
        writer.writeheader()
        writer.writerows(filas_calidad)

    dice_vi_medio = np.nanmean([r["dice_VI"] for r in filas_calidad])
    dice_myo_medio = np.nanmean([r["dice_MYO"] for r in filas_calidad])
    dice_vd_medio = np.nanmean([r["dice_VD"] for r in filas_calidad])
    print(f"[{precision}] Dice medio -> VI: {dice_vi_medio:.4f}, MYO: {dice_myo_medio:.4f}, VD: {dice_vd_medio:.4f}")

    # --- 2) FRACCION DE EYECCION POR PACIENTE ---
    filas_fe = []
    for paciente_id in sorted(volumenes_por_paciente_ia.keys()):
        vols_ia = volumenes_por_paciente_ia[paciente_id]
        vols_medico = volumenes_por_paciente_medico.get(paciente_id, [])

        vol_max_ia, vol_min_ia = max(vols_ia), min(vols_ia)
        fe_ia = ((vol_max_ia - vol_min_ia) / vol_max_ia) * 100 if vol_max_ia > 0 else np.nan

        if len(vols_medico) >= 2:
            vol_max_med, vol_min_med = max(vols_medico), min(vols_medico)
            fe_medico = ((vol_max_med - vol_min_med) / vol_max_med) * 100 if vol_max_med > 0 else np.nan
        else:
            fe_medico = np.nan

        error_abs = abs(fe_medico - fe_ia) if not np.isnan(fe_medico) else np.nan

        filas_fe.append({
            "precision": precision, "paciente": paciente_id,
            "FE_medico_%": round(fe_medico, 2) if not np.isnan(fe_medico) else "",
            "FE_IA_%": round(fe_ia, 2),
            "error_absoluto": round(error_abs, 2) if not np.isnan(error_abs) else "",
        })

    with open(f"fraccion_eyeccion_{precision}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=filas_fe.keys() if False else filas_fe[0].keys())
        writer.writeheader()
        writer.writerows(filas_fe)

    errores_validos = [r["error_absoluto"] for r in filas_fe if r["error_absoluto"] != ""]
    if errores_validos:
        mae = np.mean(errores_validos)
        print(f"[{precision}] MAE de Fraccion de Eyeccion: {mae:.2f} puntos porcentuales "
              f"(sobre {len(errores_validos)} pacientes)")


def main():
    for precision in PRECISIONES:
        procesar_precision(precision)

    print("\nTodos los CSV generados:")
    for f in sorted(glob.glob("metricas_calidad_*.csv") + glob.glob("fraccion_eyeccion_*.csv")):
        print(f"  {f}")


if __name__ == "__main__":
    main()