"""
Tiempo por TIPO DE CAPA de cada engine TensorRT (prueba directa de por que INT8 no es mas
rapido que FP16 en la Orin): suma el tiempo de las convoluciones, de las normalizaciones
(InstanceNorm + LeakyReLU, que TensorRT fusiona en kernels "__myl_...") y de las capas de
reformateo/copia, y compara engines.

PROCEDIMIENTO (en la Orin, con jetson_clocks activo; un comando cada vez)

  sudo jetson_clocks
  sudo jetson_clocks --show | grep -E "GPU|EMC"        (GPU a 918 MHz y EMC con FreqOverride=1)

  /usr/src/tensorrt/bin/trtexec --loadEngine=model_fp32.engine --iterations=300 --warmUp=500 --dumpProfile --separateProfileRun --exportProfile=perfil_fp32.json > log_perfil_fp32.txt 2>&1
  /usr/src/tensorrt/bin/trtexec --loadEngine=model_fp16.engine --iterations=300 --warmUp=500 --dumpProfile --separateProfileRun --exportProfile=perfil_fp16.json > log_perfil_fp16.txt 2>&1
  /usr/src/tensorrt/bin/trtexec --loadEngine=model_int8.engine --iterations=300 --warmUp=500 --dumpProfile --separateProfileRun --exportProfile=perfil_int8.json > log_perfil_int8.txt 2>&1

  python3 perfil_por_capa.py perfil_fp32.json perfil_fp16.json perfil_int8.json --muestra

  (--separateProfileRun hace una segunda pasada solo para perfilar, de modo que el
   perfilado no altera la latencia medida en la primera.)

OPCIONES
  --muestra   imprime 3 entradas "en crudo" del JSON para comprobar que el formato se ha leido bien
  --top N     numero de capas mas lentas que se listan por engine (por defecto 6)

SALIDA
  Tablas por consola + perfil_por_capa_resumen.csv + perfil_por_capa_detalle.csv

Notas para la memoria
  - La suma de los tiempos por capa no coincide exactamente con la latencia total de trtexec
    (el perfilado por capa anade sincronizaciones); sirve para el REPARTO, no para el total.
  - La clasificacion es por nombre de capa (ver categoria()); lo que no encaja cae en "Otras".
"""

import csv
import json
import os
import re
import sys
from collections import defaultdict

CATEGORIAS = ["Convoluciones", "Normalizacion + activacion", "Reformateo y copias", "Otras"]


def categoria(nombre):
    n = nombre.strip()
    nl = n.lower()
    if "reformatting" in nl or "copynode" in nl or nl.endswith(" copy"):
        return "Reformateo y copias"
    # TensorRT 10.x (Orin): InstanceNorm + LeakyReLU fusionadas en nodos de Myelin
    if n.startswith("__myl_") or "foreignnode" in nl:
        return "Normalizacion + activacion"
    # TensorRT 8.5 (Xavier): plugin de InstanceNormalization y activacion como PWN
    if "instancenormalization" in nl or "pwn(" in nl or "leakyrelu" in nl:
        return "Normalizacion + activacion"
    if re.search(r"/Conv(Transpose)?$", n):
        return "Convoluciones"
    return "Otras"


def leer_perfil(ruta):
    with open(ruta, encoding="utf-8", errors="replace") as f:
        datos = json.load(f)
    if isinstance(datos, dict):                       # por si alguna version envuelve la lista
        datos = next((v for v in datos.values() if isinstance(v, list)), [])
    cuenta, capas, crudo = None, [], []
    for e in datos:
        if not isinstance(e, dict):
            continue
        if "name" not in e:
            if "count" in e:
                cuenta = e["count"]
            continue
        avg = e.get("averageMs")
        if avg is None and e.get("timeMs") is not None and cuenta:
            avg = e["timeMs"] / cuenta
        if avg is None:
            continue
        capas.append((e["name"], float(avg)))
        crudo.append(e)
    return capas, cuenta, crudo


def resumir(capas):
    ms, n = defaultdict(float), defaultdict(int)
    for nombre, avg in capas:
        c = categoria(nombre)
        ms[c] += avg
        n[c] += 1
    return ms, n


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(1)
    muestra = "--muestra" in args
    top = int(args[args.index("--top") + 1]) if "--top" in args else 6
    ficheros = [a for i, a in enumerate(args)
                if not a.startswith("--") and not (i > 0 and args[i - 1] == "--top")]

    res, filas_det = {}, []
    for ruta in ficheros:
        nombre = os.path.splitext(os.path.basename(ruta))[0]
        capas, cuenta, crudo = leer_perfil(ruta)
        if not capas:
            sys.exit(f"{ruta}: no se ha podido leer ninguna capa con tiempo. Revisa el formato con --muestra "
                     f"o comprueba que se uso --exportProfile junto con --dumpProfile.")
        ms, n = resumir(capas)
        res[nombre] = (ms, n, sum(ms.values()), len(capas), cuenta)
        for nom, avg in capas:
            filas_det.append({"engine": nombre, "capa": nom, "categoria": categoria(nom), "avg_ms": round(avg, 5)})

        print(f"\n=== {nombre}: {len(capas)} capas con tiempo (iteraciones perfiladas: {cuenta}) ===")
        if muestra:
            for e in crudo[:3]:
                print("   muestra:", e)
        print(f"{'categoria':<30}{'capas':>7}{'ms/inferencia':>15}{'% del total':>13}")
        tot = res[nombre][2]
        for c in CATEGORIAS:
            if n.get(c):
                print(f"{c:<30}{n[c]:>7}{ms[c]:>15.3f}{100 * ms[c] / tot:>12.1f}%")
        print(f"{'SUMA de capas':<30}{len(capas):>7}{tot:>15.3f}")
        print(f"  {top} capas mas lentas:")
        for nom, avg in sorted(capas, key=lambda x: -x[1])[:top]:
            corto = nom if len(nom) <= 62 else nom[:59] + "..."
            print(f"    {avg:7.3f} ms  [{categoria(nom)[:5]}]  {corto}")

    # ---- comparativa entre engines
    print("\n" + "=" * 86)
    print("COMPARATIVA (ms por inferencia, suma de los tiempos medios por capa)")
    print("=" * 86)
    nombres = list(res)
    print(f"{'categoria':<30}" + "".join(f"{x[:14]:>16}" for x in nombres))
    for c in CATEGORIAS:
        print(f"{c:<30}" + "".join(f"{res[x][0].get(c, 0.0):>16.3f}" for x in nombres))
    print(f"{'SUMA':<30}" + "".join(f"{res[x][2]:>16.3f}" for x in nombres))

    f16 = next((x for x in nombres if "fp16" in x.lower()), None)
    i8 = next((x for x in nombres if "int8" in x.lower()), None)
    if f16 and i8:
        print(f"\nDIFERENCIA {i8} - {f16}  (negativo = INT8 mas rapido)")
        tot_d = 0.0
        for c in CATEGORIAS:
            d = res[i8][0].get(c, 0.0) - res[f16][0].get(c, 0.0)
            tot_d += d
            print(f"  {c:<30}{d:+9.3f} ms   (capas: {res[f16][1].get(c, 0)} en FP16, {res[i8][1].get(c, 0)} en INT8)")
        print(f"  {'TOTAL':<30}{tot_d:+9.3f} ms")
        print("\nLectura: si las convoluciones INT8 ganan tiempo y la normalizacion + los reformateos lo devuelven, "
              "se confirma la explicacion. Si las convoluciones INT8 NO ganan tiempo, el motivo es otro "
              "(convoluciones pequenas que no aprovechan los Tensor Cores en INT8).")

    with open("perfil_por_capa_resumen.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["engine", "categoria", "n_capas", "ms_por_inferencia", "pct_total"])
        for x in nombres:
            for c in CATEGORIAS:
                if res[x][1].get(c):
                    w.writerow([x, c, res[x][1][c], round(res[x][0][c], 4), round(100 * res[x][0][c] / res[x][2], 1)])
    with open("perfil_por_capa_detalle.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["engine", "capa", "categoria", "avg_ms"])
        w.writeheader()
        w.writerows(filas_det)
    print("\nGuardado: perfil_por_capa_resumen.csv y perfil_por_capa_detalle.csv")


if __name__ == "__main__":
    main()
