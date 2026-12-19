"""
Reparto de precision por capa de un engine TensorRT (analogo a la Tabla 8 del TFG
de referencia): que porcentaje de las capas de computo se ejecuta en INT8, FP16 o FP32.

Requiere engines compilados con profiling_verbosity=DETAILED (los nuestros lo estan:
FP32/FP16 con trtexec --profilingVerbosity=detailed, INT8 con build_int8_engine.py).

DOS FORMAS DE USARLO

  OJO con la version de trtexec: la opcion que evita ejecutar la inferencia se llama
  --buildOnly en TensorRT 8.5 (Xavier NX / JetPack 5) y se renombro a --skipInference
  en TensorRT 8.6. Usa la que corresponda a tu placa.

  A) Con trtexec, como hizo el TFG de referencia (--dumpLayerInfo):
       # Xavier NX, TensorRT 8.5.2.2  ->  --buildOnly
       /usr/src/tensorrt/bin/trtexec --loadEngine=model_fp32.engine --dumpLayerInfo --exportLayerInfo=capas_fp32.json --buildOnly
       /usr/src/tensorrt/bin/trtexec --loadEngine=model_fp16.engine --dumpLayerInfo --exportLayerInfo=capas_fp16.json --buildOnly
       /usr/src/tensorrt/bin/trtexec --loadEngine=model_int8.engine --dumpLayerInfo --exportLayerInfo=capas_int8.json --buildOnly
       # Orin, TensorRT 10.3         ->  --skipInference
       python3 analizar_capas_engine.py capas_fp32.json capas_fp16.json capas_int8.json

     (si prefieres la salida por pantalla en vez del JSON:
       trtexec --loadEngine=model_int8.engine --dumpLayerInfo --buildOnly > capas_int8.txt
      y pasar el .txt: el script tambien lo entiende.)

  B) Directamente desde el engine con la API Python de TensorRT:
       python3 analizar_capas_engine.py --engine model_fp32.engine model_fp16.engine model_int8.engine

OPCIONES
  --muestra   imprime 3 capas "en crudo" para comprobar que el formato se ha leido bien
  --detalle   guarda ademas un CSV con la clasificacion de CADA capa (reparto_capas_detalle.csv)

SALIDA
  Tabla por consola + reparto_capas_resumen.csv

Criterio (documentado para la memoria):
  - Se excluyen las capas de indices/forma (todo Int32/Int64/Bool) y las capas de
    reformateo (Reformat/CopyNode), que solo cambian el formato de un tensor.
  - Una capa de computo se cuenta como INT8 si alguna de sus entradas/salidas es INT8
    (o su kernel es de tipo entero), si no como FP16 si alguna es FP16, y si no como FP32.
  - Se da el reparto sobre TODAS las capas de computo y, aparte, solo sobre las capas
    con pesos (convoluciones, deconvoluciones, GEMM), que es donde se concentra el INT8.
NOTA: el formato exacto de la informacion de capas depende de la version de TensorRT.
Si algo sale como SIN_INFO, ejecutar con --muestra y revisar el formato.
"""

import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict

PATRONES_DTYPE = [
    ("INT8", re.compile(r"\bu?int8\b|\bi8\b", re.I)),
    ("FP16", re.compile(r"\bfp16\b|\bhalf\b", re.I)),
    ("FP32", re.compile(r"\bfp32\b|\bfloat\b|\btf32\b", re.I)),
    ("INT32", re.compile(r"\bint32\b|\bint64\b", re.I)),
    ("BOOL", re.compile(r"\bbool\b", re.I)),
]
PISTAS_TACTICA_INT8 = ("i8i8", "int8", "imma", "_i8_", "i8f32")
TIPOS_CON_PESOS = ("conv", "deconv", "gemm", "matmul", "fullyconnected")


# ----------------------------------------------------------------------------
# Lectura
# ----------------------------------------------------------------------------
def info_desde_engine(ruta_engine):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    with open(ruta_engine, "rb") as f, trt.Runtime(logger) as runtime:
        engine = runtime.deserialize_cuda_engine(f.read())
    if engine is None:
        raise RuntimeError(f"No se pudo deserializar {ruta_engine}")
    inspector = engine.create_engine_inspector()
    return inspector.get_engine_information(trt.LayerInformationFormat.JSON)


def _dtypes_en_texto(texto):
    """Lista de dtypes encontrados en cadenas tipo 'Row major linear INT8'."""
    encontrados = []
    for formato in re.findall(r"Format/Datatype:\s*([^}\]\n]+)", texto):
        for nombre, patron in PATRONES_DTYPE:
            if patron.search(formato):
                encontrados.append(nombre)
                break
    return encontrados


def capas_desde_json(texto):
    datos = json.loads(texto)
    capas_json = datos.get("Layers", []) if isinstance(datos, dict) else datos
    capas = []
    for c in capas_json:
        if isinstance(c, str):  # verbosity != DETAILED: solo nombres
            capas.append({"nombre": c, "tipo": "", "dt_in": [], "dt_out": [], "tactica": ""})
            continue

        def dtypes(lista):
            res = []
            for t in lista or []:
                formato = t.get("Format/Datatype", "") if isinstance(t, dict) else str(t)
                for nombre, patron in PATRONES_DTYPE:
                    if patron.search(formato):
                        res.append(nombre)
                        break
            return res

        capas.append({
            "nombre": c.get("Name", ""),
            "tipo": c.get("LayerType", "") or c.get("ParameterType", ""),
            "dt_in": dtypes(c.get("Inputs")),
            "dt_out": dtypes(c.get("Outputs")),
            "tactica": c.get("TacticName", "") or "",
        })
    return capas


def capas_desde_texto(texto):
    """Salida de texto de --dumpLayerInfo: una capa por linea con 'LayerType:'."""
    capas = []
    for linea in texto.splitlines():
        if "LayerType:" not in linea:
            continue
        i_in = linea.find("Inputs:")
        i_out = linea.find("Outputs:")
        tramo_in = linea[i_in:i_out] if (0 <= i_in < i_out) else ""
        tramo_out = linea[i_out:] if i_out >= 0 else ""
        nombre = re.search(r"Name:\s*([^,]+)", linea)
        tipo = re.search(r"LayerType:\s*([^,]+)", linea)
        tactica = re.search(r"TacticName:\s*([^,]+)", linea)
        capas.append({
            "nombre": nombre.group(1).strip() if nombre else "",
            "tipo": tipo.group(1).strip() if tipo else "",
            "dt_in": _dtypes_en_texto(tramo_in),
            "dt_out": _dtypes_en_texto(tramo_out),
            "tactica": tactica.group(1).strip() if tactica else "",
        })
    return capas


def leer_capas(ruta):
    with open(ruta, encoding="utf-8", errors="replace") as f:
        texto = f.read()
    try:
        return capas_desde_json(texto)
    except (json.JSONDecodeError, AttributeError):
        capas = capas_desde_texto(texto)
        if not capas:
            raise RuntimeError(f"No se pudo interpretar {ruta} (ni como JSON ni como texto de trtexec)")
        return capas


# ----------------------------------------------------------------------------
# Clasificacion
# ----------------------------------------------------------------------------
def clasificar(capa):
    tipo = capa["tipo"].lower()
    nombre = capa["nombre"].lower()
    todos = capa["dt_in"] + capa["dt_out"]
    tactica = capa["tactica"].lower()

    if "reformat" in tipo or "reformatting" in nombre:
        return "REFORMAT"
    if todos and all(d in ("INT32", "BOOL") for d in todos):
        return "EXCLUIDA"
    if "INT8" in todos or any(p in tactica for p in PISTAS_TACTICA_INT8):
        return "INT8"
    if "FP16" in todos:
        return "FP16"
    if "FP32" in todos:
        return "FP32"
    return "SIN_INFO"


def con_pesos(capa):
    t = capa["tipo"].lower()
    return any(p in t for p in TIPOS_CON_PESOS)


def resumir(capas):
    clases = [clasificar(c) for c in capas]
    cont_total = Counter(clases)
    computo = [(c, k) for c, k in zip(capas, clases) if k in ("INT8", "FP16", "FP32")]
    pesos = [(c, k) for c, k in computo if con_pesos(c)]

    def pct(lista):
        n = len(lista)
        cnt = Counter(k for _, k in lista)
        return n, {p: (100.0 * cnt.get(p, 0) / n if n else 0.0) for p in ("INT8", "FP16", "FP32")}, cnt

    n_c, p_c, cnt_c = pct(computo)
    n_w, p_w, cnt_w = pct(pesos)
    tf32 = sum(1 for c in capas if "tf32" in c["tactica"].lower())

    por_tipo = defaultdict(Counter)
    for c, k in computo:
        por_tipo[c["tipo"] or "?"][k] += 1

    return {
        "n_capas": len(capas), "cont_total": cont_total,
        "n_computo": n_c, "pct_computo": p_c, "cnt_computo": cnt_c,
        "n_pesos": n_w, "pct_pesos": p_w, "cnt_pesos": cnt_w,
        "n_tf32": tf32, "por_tipo": por_tipo, "clases": clases,
    }


# ----------------------------------------------------------------------------
# Salida
# ----------------------------------------------------------------------------
def imprimir(nombre, r):
    sin_info = r["cont_total"].get("SIN_INFO", 0)
    print(f"\n=== {nombre} ===")
    print(f"Capas totales: {r['n_capas']}  |  excluidas (indices/forma): {r['cont_total'].get('EXCLUIDA', 0)}"
          f"  |  reformateo: {r['cont_total'].get('REFORMAT', 0)}  |  sin info de tipo de dato: {sin_info}")
    print(f"Capas de computo: {r['n_computo']}")
    print(f"  INT8: {r['pct_computo']['INT8']:5.1f} %  ({r['cnt_computo'].get('INT8', 0)})"
          f"   FP16: {r['pct_computo']['FP16']:5.1f} %  ({r['cnt_computo'].get('FP16', 0)})"
          f"   FP32: {r['pct_computo']['FP32']:5.1f} %  ({r['cnt_computo'].get('FP32', 0)})")
    print(f"Solo capas con pesos (conv/deconv/gemm): {r['n_pesos']}")
    print(f"  INT8: {r['pct_pesos']['INT8']:5.1f} %  ({r['cnt_pesos'].get('INT8', 0)})"
          f"   FP16: {r['pct_pesos']['FP16']:5.1f} %  ({r['cnt_pesos'].get('FP16', 0)})"
          f"   FP32: {r['pct_pesos']['FP32']:5.1f} %  ({r['cnt_pesos'].get('FP32', 0)})")
    print(f"Capas con kernel TF32 (solo informativo): {r['n_tf32']}")
    if sin_info and sin_info == r["n_capas"]:
        print("  AVISO: ninguna capa trae tipo de dato. El engine no se compilo con "
              "profiling_verbosity=DETAILED, o el formato no se ha reconocido (usar --muestra).")
    print("Por tipo de capa (computo):")
    for tipo, cnt in sorted(r["por_tipo"].items(), key=lambda kv: -sum(kv[1].values()))[:10]:
        print(f"  {tipo:<28} INT8={cnt.get('INT8', 0):<4} FP16={cnt.get('FP16', 0):<4} FP32={cnt.get('FP32', 0):<4}")


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(1)

    desde_engine = "--engine" in args
    muestra = "--muestra" in args
    detalle = "--detalle" in args
    ficheros = [a for a in args if not a.startswith("--")]

    resultados = {}
    detalle_filas = []
    for ruta in ficheros:
        nombre = os.path.splitext(os.path.basename(ruta))[0]
        if desde_engine:
            capas = capas_desde_json(info_desde_engine(ruta))
        else:
            capas = leer_capas(ruta)
        r = resumir(capas)
        resultados[nombre] = r
        imprimir(nombre, r)

        if muestra:
            print("  -- muestra de capas (en crudo) --")
            vistas = set()
            for c, k in zip(capas, r["clases"]):
                if k not in vistas and len(vistas) < 3:
                    vistas.add(k)
                    print(f"  [{k}] {c}")

        for c, k in zip(capas, r["clases"]):
            detalle_filas.append({"engine": nombre, "capa": c["nombre"], "tipo": c["tipo"],
                                  "clase": k, "dtypes_in": "/".join(c["dt_in"]),
                                  "dtypes_out": "/".join(c["dt_out"]), "tactica": c["tactica"]})

    print("\n" + "=" * 78)
    print("RESUMEN (equivalente a la Tabla 8 del TFG de referencia; % sobre capas de computo)")
    print("=" * 78)
    print(f"{'Engine':<22}{'INT8':>8}{'FP16':>8}{'FP32':>8}   | solo capas con pesos: INT8 / FP16 / FP32")
    for nombre, r in resultados.items():
        p, w = r["pct_computo"], r["pct_pesos"]
        print(f"{nombre:<22}{p['INT8']:>7.1f}%{p['FP16']:>7.1f}%{p['FP32']:>7.1f}%   |"
              f" {w['INT8']:>6.1f}% / {w['FP16']:>5.1f}% / {w['FP32']:>5.1f}%")

    with open("reparto_capas_resumen.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["engine", "n_capas_computo", "pct_INT8", "pct_FP16", "pct_FP32",
                     "n_capas_con_pesos", "pesos_pct_INT8", "pesos_pct_FP16", "pesos_pct_FP32", "capas_tf32"])
        for nombre, r in resultados.items():
            wr.writerow([nombre, r["n_computo"],
                         round(r["pct_computo"]["INT8"], 1), round(r["pct_computo"]["FP16"], 1),
                         round(r["pct_computo"]["FP32"], 1), r["n_pesos"],
                         round(r["pct_pesos"]["INT8"], 1), round(r["pct_pesos"]["FP16"], 1),
                         round(r["pct_pesos"]["FP32"], 1), r["n_tf32"]])
    print("\nGuardado: reparto_capas_resumen.csv")

    if detalle:
        with open("reparto_capas_detalle.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(detalle_filas[0].keys()))
            wr.writeheader()
            wr.writerows(detalle_filas)
        print("Guardado: reparto_capas_detalle.csv")


if __name__ == "__main__":
    main()
