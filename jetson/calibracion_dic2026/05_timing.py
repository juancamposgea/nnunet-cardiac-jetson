"""
Paso T2. Tiempos del pipeline completo en la cohorte timing-20, igual que
segmentar_timing_20.py (mismo bucle, mismas etapas cronometradas), pero con la
lista de motores como argumento y sin tocar nada de la campana original.

Uso:
    python3 05_timing.py <carpeta_timing_20> tag1=motor1.engine tag2=motor2.engine ...
Salida:
    tiempos_timing20_dic.json, segmentaciones_timing_dic_<tag>/
"""
import sys, os, glob, json, time
import torch
import nibabel as nib
from inferencia_jetson import cargar_y_preprocesar, segmentar_volumen, reconvertir_a_espacio_original, MotorTensorRT

carpeta = sys.argv[1]
motores = dict(a.split("=", 1) for a in sys.argv[2:])
archivos = sorted(glob.glob(os.path.join(carpeta, "*.nii.gz")))
print(f"{len(archivos)} volumenes en {carpeta}; motores: {motores}", flush=True)
if not archivos:
    sys.exit("No hay volumenes")
salida_json = "tiempos_timing20_dic.json"
if os.path.exists(salida_json):
    sys.exit(f"{salida_json} ya existe: no se sobrescribe")

filas, carga = [], {}
for tag, ruta_engine in motores.items():
    salida = f"segmentaciones_timing_dic_{tag}"
    os.makedirs(salida, exist_ok=True)
    t0 = time.time(); motor = MotorTensorRT(ruta_engine); carga[tag] = round(time.time() - t0, 3)
    print(f"\n=== {tag} ({ruta_engine}) carga {carga[tag]} s", flush=True)
    for i, ruta in enumerate(archivos, 1):
        case_id = os.path.basename(ruta).replace("_0000.nii.gz", "")
        try:
            t0 = time.time(); data_norm, prop = cargar_y_preprocesar(ruta); t_pre = time.time() - t0
            t0 = time.time(); logits = segmentar_volumen(data_norm, motor); t_inf = time.time() - t0
            t0 = time.time(); seg = reconvertir_a_espacio_original(logits, prop); t_rec = time.time() - t0
            img = nib.load(ruta)
            nib.save(nib.Nifti1Image(seg, img.affine, img.header), os.path.join(salida, f"{case_id}.nii.gz"))
            filas.append({"engine": tag, "case_id": case_id, "n_slices": int(data_norm.shape[0]),
                          "t_preprocesado_s": round(t_pre, 4), "t_inferencia_s": round(t_inf, 4),
                          "t_reconversion_s": round(t_rec, 4), "t_total_s": round(t_pre + t_inf + t_rec, 4)})
        except Exception as e:
            print(f"  [{tag}] {case_id}: ERROR {e}", flush=True)
            filas.append({"engine": tag, "case_id": case_id, "error": str(e)})
        if i % 50 == 0 or i == len(archivos):
            print(f"  [{tag}] {i}/{len(archivos)}", flush=True)
    del motor
    torch.cuda.empty_cache()

with open(salida_json, "w") as f:
    json.dump({"tiempos_carga_engine_s": carga, "mediciones": filas}, f, indent=1)
for tag in motores:
    ok = [r["t_total_s"] for r in filas if r["engine"] == tag and "error" not in r]
    ok.sort()
    print(f"{tag}: {len(ok)} volumenes, mediana {ok[len(ok)//2]:.3f} s/volumen, total {sum(ok):.1f} s")
