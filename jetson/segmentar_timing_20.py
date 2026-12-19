"""
Segmenta TODOS los volumenes de pacientes_timing_20 con las 3 precisiones,
guardando cada segmentacion (para poder verla y calcular FE en Colab despues,
aunque no haya etiqueta medica con la que comparar) y midiendo tiempos por volumen.

Antes de lanzar este script, inicia tegrastats en otra terminal/monitor:
    sudo tegrastats --interval 500 --logfile tegrastats_timing_20.log

Uso:
    python3 segmentar_timing_20.py pacientes_timing_20
"""

import sys
import os
import glob
import json
import time
import torch

from inferencia_jetson import cargar_y_preprocesar, segmentar_volumen, reconvertir_a_espacio_original, MotorTensorRT
import nibabel as nib
import numpy as np

ENGINES = {
    "fp32": "model_fp32.engine",
    "fp16": "model_fp16.engine",
    "int8": "model_int8.engine",
}


def main():
    if len(sys.argv) < 2:
        print("Uso: python3 segmentar_timing_20.py <carpeta_pacientes_timing_20>")
        sys.exit(1)

    carpeta_imagenes = sys.argv[1]
    archivos = sorted(glob.glob(os.path.join(carpeta_imagenes, "*.nii.gz")))
    print(f"{len(archivos)} volumenes encontrados en {carpeta_imagenes}")

    if not archivos:
        print("No hay volumenes que procesar. Revisa la ruta.")
        sys.exit(1)

    resultados_tiempos = []
    tiempos_carga_engine = {}

    for nombre_engine, ruta_engine in ENGINES.items():
        print(f"\n{'='*60}")
        print(f"=== Precision: {nombre_engine} ({ruta_engine}) ===")
        print(f"{'='*60}")

        # OJO: nombres de carpeta distintos a los del conjunto de test (segmentaciones_fp32/...)
        # para no sobrescribir esos resultados ya guardados
        carpeta_salida = f"segmentaciones_timing_{nombre_engine}"
        os.makedirs(carpeta_salida, exist_ok=True)

        t0 = time.time()
        motor = MotorTensorRT(ruta_engine)
        tiempo_carga = time.time() - t0
        tiempos_carga_engine[nombre_engine] = round(tiempo_carga, 3)
        print(f"Tiempo de carga del engine: {tiempo_carga:.3f}s")

        for i, ruta_volumen in enumerate(archivos, 1):
            nombre_fichero = os.path.basename(ruta_volumen)
            case_id = nombre_fichero.replace("_0000.nii.gz", "")

            try:
                t0 = time.time()
                data_norm, propiedades = cargar_y_preprocesar(ruta_volumen)
                t_preproc = time.time() - t0

                t0 = time.time()
                logits = segmentar_volumen(data_norm, motor)
                t_inferencia = time.time() - t0

                t0 = time.time()
                seg = reconvertir_a_espacio_original(logits, propiedades)
                t_reconv = time.time() - t0

                img_original = nib.load(ruta_volumen)
                seg_nifti = nib.Nifti1Image(seg, img_original.affine, img_original.header)
                ruta_salida = os.path.join(carpeta_salida, f"{case_id}.nii.gz")
                nib.save(seg_nifti, ruta_salida)

                t_total = t_preproc + t_inferencia + t_reconv
                fila = {
                    "engine": nombre_engine,
                    "case_id": case_id,
                    "n_slices": data_norm.shape[0],
                    "t_preprocesado_s": round(t_preproc, 4),
                    "t_inferencia_s": round(t_inferencia, 4),
                    "t_reconversion_s": round(t_reconv, 4),
                    "t_total_s": round(t_total, 4),
                }
                resultados_tiempos.append(fila)

                if i % 20 == 0 or i == len(archivos):
                    print(f"  [{nombre_engine}] {i}/{len(archivos)} completados "
                          f"(ultimo: {case_id}, {t_total:.3f}s)")

            except Exception as e:
                print(f"  [{nombre_engine}] {case_id}: ERROR - {e}")
                resultados_tiempos.append({
                    "engine": nombre_engine, "case_id": case_id, "error": str(e),
                })

        del motor
        torch.cuda.empty_cache()
        print(f"Precision {nombre_engine} completada. Segmentaciones en: {carpeta_salida}/")

    salida = {
        "tiempos_carga_engine_s": tiempos_carga_engine,
        "mediciones": resultados_tiempos,
    }
    with open("resultados_tiempos_timing_20.json", "w") as f:
        json.dump(salida, f, indent=2)

    print(f"\n{'='*60}")
    print("RESUMEN FINAL")
    print(f"{'='*60}")

    pacientes_unicos = set(r["case_id"].split("_t")[0] for r in resultados_tiempos if "error" not in r)

    for nombre_engine in ENGINES:
        ok = [r for r in resultados_tiempos if r.get("engine") == nombre_engine and "error" not in r]
        errores = [r for r in resultados_tiempos if r.get("engine") == nombre_engine and "error" in r]
        if ok:
            media = sum(r["t_total_s"] for r in ok) / len(ok)
            tiempo_total_precision = sum(r["t_total_s"] for r in ok)
            tiempo_por_paciente = tiempo_total_precision / len(pacientes_unicos)
            print(f"{nombre_engine}: {len(ok)} OK, {len(errores)} errores, "
                  f"tiempo medio = {media:.3f}s/volumen, "
                  f"tiempo total = {tiempo_total_precision:.1f}s, "
                  f"~{tiempo_por_paciente:.1f}s/paciente completo ({len(pacientes_unicos)} pacientes)")

    print(f"\nResultados de tiempos guardados en: resultados_tiempos_timing_20.json")
    print("Segmentaciones guardadas en: segmentaciones_timing_fp32/, segmentaciones_timing_fp16/, segmentaciones_timing_int8/")


if __name__ == "__main__":
    main()