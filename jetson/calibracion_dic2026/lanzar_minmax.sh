#!/bin/bash
# Reintento de MinMax + reparto de capas con trtexec (como en octubre).
# Uso (en la Xavier, carpeta dic2026):  nohup bash lanzar_minmax.sh > logs_minmax.txt 2>&1 &
cd "$(dirname "$0")"
TRTEXEC=/usr/src/tensorrt/bin/trtexec
echo "== $(date) inicio reintento minmax"; free -h
[ -f model_int8_orig_minmax.engine ] || python3 02_build_int8.py --algo minmax --calib ../calibracion_int8_npy --tag orig_minmax > logs/build_orig_minmax_2.txt 2>&1
if [ -f model_int8_orig_minmax.engine ]; then
  echo "== $(date) segmentacion"
  python3 03_segmentar.py /mnt/ssd/juan/datos/imagesVal_3D orig_minmax > logs/segmentar_orig_minmax.txt 2>&1
  echo "== $(date) metricas"
  python3 04_metricas.py /mnt/ssd/juan/datos/labelsVal_3D orig_minmax > logs/metricas_orig_minmax.txt 2>&1
else
  echo "MinMax ha vuelto a fallar: ver logs/build_orig_minmax_2.txt"
fi
echo "== $(date) reparto de capas con trtexec"
for t in orig_minmax orig_percentil v2_entropy v3_entropy; do
  [ -f model_int8_$t.engine ] && $TRTEXEC --loadEngine=model_int8_$t.engine --dumpLayerInfo --exportLayerInfo=capas_int8_$t.json --skipInference > logs/trtexec_capas_$t.txt 2>&1
done
python3 ../analizar_capas_engine.py capas_int8_*.json > logs/capas_2.txt 2>&1
tar czf resultados_dic2026_2.tar.gz logs *.csv *.json
echo "== $(date) FIN minmax"
