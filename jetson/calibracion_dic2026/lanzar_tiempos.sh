#!/bin/bash
# Campana de tiempos y energia (relojes fijados). ANTES de lanzarlo, con sudo:
#   sudo jetson_clocks ; sudo tegrastats --start --interval 500 --logfile <dic2026>/tegrastats_dic.log
# Lanzar:  nohup bash lanzar_tiempos.sh > logs_tiempos.txt 2>&1 &
cd "$(dirname "$0")"
mkdir -p logs
TRTEXEC=/usr/src/tensorrt/bin/trtexec
T20=$(ls -d /mnt/ssd/juan/datos/pacientes_timing_20 /mnt/ssd/juan/despliegue/pacientes_timing_20 2>/dev/null | head -1)
[ -n "$T20" ] || { echo "No encuentro pacientes_timing_20"; exit 1; }
MOTORES="fp16_articulo=../model_fp16.engine int8_articulo=../model_int8.engine int8_minmax=model_int8_orig_minmax.engine int8_percentil=model_int8_orig_percentil.engine"

echo "== $(date) inicio  (timing-20: $T20)"; nvpmodel -q 2>/dev/null | head -1
echo "== $(date) paso T1: energia (50 volumenes por motor)"
python3 07_potencia.py medir "$T20" $MOTORES > logs/potencia_medir.txt 2>&1

echo "== $(date) paso T2: latencia con trtexec (como en el articulo)"
for par in $MOTORES; do tag=${par%%=*}; eng=${par#*=}
  $TRTEXEC --loadEngine=$eng --iterations=200 --warmUp=1000 --avgRuns=100 > logs/lat_$tag.txt 2>&1
  echo "$tag: $(grep -m1 'GPU Compute Time' logs/lat_$tag.txt)"
done

echo "== $(date) paso T3: pipeline completo en timing-20"
python3 05_timing.py "$T20" $MOTORES > logs/timing20.txt 2>&1
tail -5 logs/timing20.txt

echo "== $(date) paso T4: analisis de energia"
python3 07_potencia.py analizar tegrastats_dic.log > logs/potencia_analizar.txt 2>&1
cat logs/potencia_analizar.txt | tail -8

tar czf resultados_tiempos_dic.tar.gz logs *.json *.csv tegrastats_dic.log 2>/dev/null
ls -la resultados_tiempos_dic.tar.gz
echo "== $(date) FIN tiempos"
