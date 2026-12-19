"""
Paso 3. Segmenta los 848 volumenes de test con uno o varios engines INT8 nuevos.

Mismo procedimiento que segmentar_test_completo.py (preprocesado, ventana
deslizante, vuelta al espacio original y guardado NIfTI), pero:
  - cada engine escribe en su propia carpeta segmentaciones_int8_<tag>/
  - si esa carpeta ya existe y no esta vacia, se salta (no se sobrescribe nada)
  - los tiempos van a tiempos_int8_<tag>.json

Uso:
    python3 03_segmentar.py /mnt/ssd/juan/datos/imagesVal_3D v2_entropy v2_minmax v2_percentil v3_entropy
"""
import sys, os, glob, json, time
import numpy as np
import nibabel as nib
import torch
from inferencia_jetson import cargar_y_preprocesar, segmentar_volumen, reconvertir_a_espacio_original, MotorTensorRT


def segmentar(tag, archivos):
    engine = f"model_int8_{tag}.engine"
    salida = f"segmentaciones_int8_{tag}"
    if not os.path.exists(engine):
        print(f"[{tag}] no existe {engine}: se salta"); return
    if os.path.isdir(salida) and os.listdir(salida):
        print(f"[{tag}] {salida}/ ya tiene ficheros: se salta para no sobrescribir"); return
    os.makedirs(salida, exist_ok=True)
    motor = MotorTensorRT(engine)
    filas = []
    t_ini = time.time()
    for i, ruta in enumerate(archivos, 1):
        case_id = os.path.basename(ruta).replace("_0000.nii.gz", "")
        try:
            t0 = time.time(); data_norm, prop = cargar_y_preprocesar(ruta); t1 = time.time()
            logits = segmentar_volumen(data_norm, motor); t2 = time.time()
            seg = reconvertir_a_espacio_original(logits, prop); t3 = time.time()
            img = nib.load(ruta)
            nib.save(nib.Nifti1Image(seg, img.affine, img.header), os.path.join(salida, f"{case_id}.nii.gz"))
            filas.append({"engine": f"int8_{tag}", "case_id": case_id, "n_slices": int(data_norm.shape[0]),
                          "t_preprocesado_s": round(t1 - t0, 4), "t_inferencia_s": round(t2 - t1, 4),
                          "t_reconversion_s": round(t3 - t2, 4), "t_total_s": round(t3 - t0, 4)})
        except Exception as e:
            print(f"[{tag}] {case_id}: ERROR {e}")
            filas.append({"engine": f"int8_{tag}", "case_id": case_id, "error": str(e)})
        if i % 50 == 0 or i == len(archivos):
            print(f"[{tag}] {i}/{len(archivos)}  ({(time.time()-t_ini)/60:.1f} min)", flush=True)
    with open(f"tiempos_int8_{tag}.json", "w") as f:
        json.dump(filas, f, indent=1)
    del motor
    torch.cuda.empty_cache()
    print(f"[{tag}] terminado: {salida}/")


def main():
    carpeta, tags = sys.argv[1], sys.argv[2:]
    archivos = sorted(glob.glob(os.path.join(carpeta, "*_0000.nii.gz")))
    print(f"{len(archivos)} volumenes en {carpeta}; engines: {tags}")
    if not archivos:
        sys.exit("No hay volumenes: revisa la ruta")
    for tag in tags:
        segmentar(tag, archivos)


if __name__ == "__main__":
    main()
