"""
Potencia media y uso de GPU POR PRECISION (columnas "Pot. (W)" y "GPU (%)" de la
Tabla 5 del TFG de referencia). El log de tegrastats que ya tenemos mezcla las tres
precisiones y no se puede separar con fiabilidad, asi que se repite una medicion corta
registrando la ventana de tiempo de cada motor.

PROCEDIMIENTO (misma receta en Orin y en Xavier NX; fijar antes el modo de potencia)

  0) sudo nvpmodel -m <modo maximo>     (Orin: 25W; Xavier NX: el equivalente a MAXN)
     sudo jetson_clocks
  1) Terminal A:   sudo tegrastats --interval 500 --logfile tegrastats_potencia.log
  2) Terminal B:   python3 medir_potencia_por_precision.py medir pacientes_timing_20 --n 100
                   (en la Xavier NX, que es ~2x mas lenta, considera --n 50)
                   (100 volumenes por precision, repartidos por toda la carpeta; ~2-3 min por motor)
  3) Terminal A:   Ctrl+C para parar tegrastats
  4) Terminal B:   python3 medir_potencia_por_precision.py analizar tegrastats_potencia.log ventanas_potencia.json

  El paso 4 solo necesita pandas y puede ejecutarse tambien en Colab o en el portatil.

SALIDA del paso 4: tabla (potencia media y de pico, desglose VDD_CPU_GPU_CV / VDD_SOC,
potencia sobre reposo, uso de GPU y temperatura por precision) y potencia_por_precision.csv.

Notas para la memoria:
  - Mide el pipeline completo (preprocesado en CPU + inferencia + reconversion), como el resto
    de tiempos del trabajo; no solo el bucle de GPU de trtexec.
  - Se mide un periodo de reposo inicial para poder dar tambien la potencia por encima del reposo.
  - El orden de los motores es siempre FP32, FP16, INT8 (hay una pausa entre ellos); con el reloj
    bloqueado la deriva termica es pequena, pero conviene mencionarlo.
"""

import glob
import json
import os
import re
import sys
import time
from datetime import datetime

FORMATO_FECHA = "%m-%d-%Y %H:%M:%S"   # mismo formato que escribe tegrastats
ENGINES = {"fp32": "model_fp32.engine", "fp16": "model_fp16.engine", "int8": "model_int8.engine"}


# ----------------------------------------------------------------------------
# PASO 2: medir (ejecuta el pipeline y anota las ventanas de tiempo)
# ----------------------------------------------------------------------------
def medir(carpeta, n_volumenes=100, reposo_s=20, pausa_s=15, engines=None, ventanas_out="ventanas_potencia.json"):
    import torch
    from inferencia_jetson import (cargar_y_preprocesar, segmentar_volumen,
                                   reconvertir_a_espacio_original, MotorTensorRT)

    engines = engines or ENGINES
    archivos = sorted(glob.glob(os.path.join(carpeta, "*.nii.gz")))
    if not archivos:
        sys.exit(f"No hay volumenes en {carpeta}")
    paso = max(1, len(archivos) // n_volumenes)
    muestra = archivos[::paso][:n_volumenes]
    print(f"{len(archivos)} volumenes en la carpeta -> se usan {len(muestra)} (1 de cada {paso}) por precision")

    def procesar(ruta):
        data_norm, propiedades = cargar_y_preprocesar(ruta)
        logits = segmentar_volumen(data_norm, motor)
        reconvertir_a_espacio_original(logits, propiedades)

    def ahora():
        return datetime.now().strftime(FORMATO_FECHA)

    ventanas = []
    print(f"\nReposo de {reposo_s} s (no toques nada) ...")
    ini = ahora()
    time.sleep(reposo_s)
    ventanas.append({"etiqueta": "reposo", "inicio": ini, "fin": ahora()})

    for nombre, ruta_engine in engines.items():
        print(f"\n=== {nombre}: {ruta_engine} ===")
        motor = MotorTensorRT(ruta_engine)
        for ruta in muestra[:3]:          # calentamiento, fuera de la ventana
            procesar(ruta)
        ini = ahora()
        t0 = time.time()
        for i, ruta in enumerate(muestra, 1):
            procesar(ruta)
            if i % 25 == 0 or i == len(muestra):
                print(f"  {i}/{len(muestra)}")
        dur = time.time() - t0
        fin = ahora()
        ventanas.append({"etiqueta": nombre, "inicio": ini, "fin": fin,
                         "n_volumenes": len(muestra), "duracion_s": round(dur, 2)})
        print(f"  ventana {ini} -> {fin} ({dur:.1f} s, {dur / len(muestra):.3f} s/volumen)")
        del motor
        torch.cuda.empty_cache()
        time.sleep(pausa_s)

    with open(ventanas_out, "w") as f:
        json.dump(ventanas, f, indent=2)
    print(f"\nVentanas guardadas en {ventanas_out}. Ahora para tegrastats (Ctrl+C) y ejecuta el paso 4.")


# ----------------------------------------------------------------------------
# PASO 4: analizar (cruza el log de tegrastats con las ventanas)
# ----------------------------------------------------------------------------
def analizar(ruta_log, ruta_ventanas, salida_csv="potencia_por_precision.csv"):
    import pandas as pd

    p_fecha = re.compile(r"^(\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2})")
    p_pot = re.compile(r"VDD_IN (\d+)mW")
    p_gpu = re.compile(r"GR3D_FREQ (\d+)%")
    # La Orin escribe "gpu@45C" y la Xavier NX "GPU@45C": insensible a mayusculas
    p_tmp = re.compile(r"gpu@([\d.]+)C", re.I)
    # Railes adicionales, utiles para desglosar consumo (ambas placas los tienen)
    p_cpugpu = re.compile(r"VDD_CPU_GPU_CV (\d+)mW")
    p_soc = re.compile(r"VDD_SOC (\d+)mW")

    filas = []
    with open(ruta_log, errors="replace") as f:
        for linea in f:
            m_f, m_p = p_fecha.search(linea), p_pot.search(linea)
            if not (m_f and m_p):
                continue
            m_g, m_t = p_gpu.search(linea), p_tmp.search(linea)
            m_cg, m_s = p_cpugpu.search(linea), p_soc.search(linea)
            filas.append({
                "t": datetime.strptime(m_f.group(1), FORMATO_FECHA),
                "pot_W": int(m_p.group(1)) / 1000.0,
                "pot_cpu_gpu_cv_W": int(m_cg.group(1)) / 1000.0 if m_cg else float("nan"),
                "pot_soc_W": int(m_s.group(1)) / 1000.0 if m_s else float("nan"),
                "gpu_pct": float(m_g.group(1)) if m_g else float("nan"),
                "temp_C": float(m_t.group(1)) if m_t else float("nan"),
            })
    if not filas:
        sys.exit("No se pudo leer ninguna muestra del log (campos de fecha / VDD_IN).")
    df = pd.DataFrame(filas)
    print(f"{len(df)} muestras de tegrastats ({df['t'].min()} -> {df['t'].max()})")

    with open(ruta_ventanas) as f:
        ventanas = json.load(f)

    res = []
    for v in ventanas:
        ini = datetime.strptime(v["inicio"], FORMATO_FECHA)
        fin = datetime.strptime(v["fin"], FORMATO_FECHA)
        sub = df[(df["t"] >= ini) & (df["t"] < fin)]   # intervalo semiabierto: una muestra no cuenta en dos ventanas
        res.append({
            "precision": v["etiqueta"], "n_muestras": len(sub),
            "pot_media_W": round(sub["pot_W"].mean(), 2) if len(sub) else float("nan"),
            "pot_max_W": round(sub["pot_W"].max(), 2) if len(sub) else float("nan"),
            "pot_cpu_gpu_cv_W": round(sub["pot_cpu_gpu_cv_W"].mean(), 2) if len(sub) else float("nan"),
            "pot_soc_W": round(sub["pot_soc_W"].mean(), 2) if len(sub) else float("nan"),
            "gpu_media_pct": round(sub["gpu_pct"].mean(), 1) if len(sub) else float("nan"),
            "temp_media_C": round(sub["temp_C"].mean(), 1) if len(sub) else float("nan"),
            "duracion_s": v.get("duracion_s", ""),
        })
    tabla = pd.DataFrame(res)

    reposo = tabla.loc[tabla["precision"] == "reposo", "pot_media_W"]
    if len(reposo) and reposo.iloc[0] == reposo.iloc[0]:
        tabla["pot_sobre_reposo_W"] = (tabla["pot_media_W"] - reposo.iloc[0]).round(2)

    pd.set_option("display.width", 160)
    print("\n" + tabla.to_string(index=False))
    tabla.to_csv(salida_csv, index=False)
    print(f"\nGuardado: {salida_csv}")
    pocos = tabla[(tabla["n_muestras"] < 20) & (tabla["precision"] != "reposo")]
    if len(pocos):
        print("AVISO: hay ventanas con menos de 20 muestras; revisa que tegrastats estuviera activo "
              "durante toda la medicion y que el reloj del sistema no se haya movido.")


def main():
    a = sys.argv[1:]
    if not a or a[0] not in ("medir", "analizar"):
        print(__doc__)
        sys.exit(1)
    if a[0] == "medir":
        if len(a) < 2:
            sys.exit("Uso: medir_potencia_por_precision.py medir <carpeta_volumenes> [--n 100]")
        n = int(a[a.index("--n") + 1]) if "--n" in a else 100
        medir(a[1], n_volumenes=n)
    else:
        if len(a) < 3:
            sys.exit("Uso: medir_potencia_por_precision.py analizar <tegrastats.log> <ventanas_potencia.json>")
        analizar(a[1], a[2])


if __name__ == "__main__":
    main()
