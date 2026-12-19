#!/bin/bash
# Lanza los pasos 1-5 seguidos y sin supervision. Se ejecuta con:
#   nohup bash lanzar_todo.sh > logs/todo.txt 2>&1 &
# Cada paso deja su propio log en logs/. Si un paso falla, los siguientes que
# dependan de el simplemente se saltan (no se sobrescribe nada ya existente).
cd "$(dirname "$0")"
mkdir -p logs
IMAGES=/mnt/ssd/juan/datos/imagesVal_3D
LABELS=/mnt/ssd/juan/datos/labelsVal_3D
TAGS="orig_minmax orig_percentil v2_entropy v3_entropy"

echo "== $(date) inicio"; nvpmodel -q; echo

echo "== $(date) paso 1: conjuntos de calibracion"
[ -d calib_v2_npy ] || python3 01_generar_calibracion.py calib_nifti    calib_v2_npy > logs/calib_v2.txt 2>&1
[ -d calib_v3_npy ] || python3 01_generar_calibracion.py calib_nifti_v3 calib_v3_npy > logs/calib_v3.txt 2>&1
python3 00_comprobar.py calib_v2_npy > logs/comprobar_v2.txt
python3 00_comprobar.py calib_v3_npy > logs/comprobar_v3.txt

echo "== $(date) paso 2: engines INT8"
[ -f model_int8_orig_minmax.engine ]    || python3 02_build_int8.py --algo minmax     --calib ../calibracion_int8_npy --tag orig_minmax    > logs/build_orig_minmax.txt 2>&1
[ -f model_int8_orig_percentil.engine ] || python3 02_build_int8.py --algo percentile --calib ../calibracion_int8_npy --tag orig_percentil > logs/build_orig_percentil.txt 2>&1
[ -f model_int8_v2_entropy.engine ]     || python3 02_build_int8.py --algo entropy    --calib calib_v2_npy           --tag v2_entropy     > logs/build_v2_entropy.txt 2>&1
[ -f model_int8_v3_entropy.engine ]     || python3 02_build_int8.py --algo entropy    --calib calib_v3_npy           --tag v3_entropy     > logs/build_v3_entropy.txt 2>&1
ls -la model_int8_*.engine

echo "== $(date) paso 3: segmentacion de los 848 volumenes"
python3 03_segmentar.py $IMAGES $TAGS > logs/segmentar.txt 2>&1

echo "== $(date) paso 4: metricas"
python3 04_metricas.py $LABELS $TAGS > logs/metricas.txt 2>&1

echo "== $(date) paso 5: reparto de precision por capa"
ENG=""; for t in $TAGS; do [ -f model_int8_$t.engine ] && ENG="$ENG model_int8_$t.engine"; done
python3 ../analizar_capas_engine.py --engine ../model_int8.engine $ENG > logs/capas.txt 2>&1

echo "== $(date) paso 6: empaquetar resultados"
tar czf resultados_dic2026.tar.gz logs *.csv *.json  2>/dev/null
ls -la resultados_dic2026.tar.gz
echo "== $(date) FIN"
