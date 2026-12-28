#!/bin/bash
# Prueba INT8 (percentil) con FP16 habilitado. Xavier NX, 27-12-2026.
#   bash lanzar.sh comprobar                          revisa todo sin medir nada
#   nohup bash lanzar.sh > registro.txt 2>&1 &        lanza la prueba completa
# Todo se escribe en esta carpeta. No modifica nada de despliegue/ ni de dic2026/.
cd "$(dirname "$0")" || exit 1
BASE=${BASE:-/mnt/ssd/juan/despliegue}; DATOS=${DATOS:-/mnt/ssd/juan/datos}
TRTEXEC=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}
DIC=$BASE/dic2026; TAG=percentil_fp16; NUEVO=model_int8_$TAG.engine
export PYTHONPATH=$DIC:$BASE
PRIMERO() { for f in "$@"; do [ -e "$f" ] && { echo "$f"; return; }; done; }
T20=$(PRIMERO $DATOS/pacientes_timing_20 $BASE/pacientes_timing_20)
FP16=$BASE/model_fp16.engine; PERC=$DIC/model_int8_orig_percentil.engine
MOTORES="fp16_articulo=$FP16 int8_percentil=$PERC int8_percentil_fp16=$NUEVO"
FALLOS=0
mira() { if [ -n "$2" ] && [ -e "$2" ]; then echo "  OK     $1"; else echo "  FALTA  $1  ($2)"; FALLOS=$((FALLOS+1)); fi; }

comprobar() {
  echo "== ficheros"
  mira "modelo ONNX" "$BASE/model.onnx";            mira "pesos del ONNX" "$BASE/model.onnx.data"
  mira "motor FP16" "$FP16";                        mira "motor INT8 percentil de diciembre" "$PERC"
  mira "cortes de calibracion" "$BASE/calibracion_int8_npy"
  mira "test: imagenes" "$DATOS/imagesVal_3D";      mira "test: anotaciones" "$DATOS/labelsVal_3D"
  mira "pacientes de tiempo" "$T20";                mira "trtexec" "$TRTEXEC"
  for m in inferencia_jetson calcular_metricas_y_fe medir_potencia_por_precision analizar_capas_engine; do
    mira "$m.py" "$(PRIMERO $DIC/$m.py $BASE/$m.py)"; done
  echo "  cortes: $(ls $BASE/calibracion_int8_npy/*.npy 2>/dev/null | wc -l) (235)   test: $(ls $DATOS/imagesVal_3D/*.nii.gz 2>/dev/null | wc -l) (848)   tiempo: $(ls $T20/*.nii.gz 2>/dev/null | wc -l) (556)"
  echo "== condiciones"
  nvpmodel -q 2>/dev/null | head -1
  CPU=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq 2>/dev/null)
  [ "$CPU" = 1420800 ] && echo "  OK     relojes fijados" || echo "  AVISO  relojes sin fijar (CPU minima: $CPU): falta sudo jetson_clocks"
  pgrep -x Xorg >/dev/null || pgrep -x gnome-shell >/dev/null && echo "  AVISO  hay escritorio abierto" || echo "  OK     sin escritorio"
  pgrep tegrastats >/dev/null && echo "  OK     tegrastats en marcha" || echo "  AVISO  tegrastats parado"
  free -h | sed -n 2,3p; df -h . | tail -1
  [ $FALLOS -eq 0 ] && echo "== TODO LISTO" || echo "== FALTAN $FALLOS FICHEROS: no lances la prueba"
}

if [ "$1" = comprobar ]; then comprobar; exit; fi

mkdir -p logs
echo "== $(date) inicio"; comprobar; [ $FALLOS -eq 0 ] || exit 1
[ -e $NUEVO ] && { echo "$NUEVO ya existe: no se sobrescribe"; exit 1; }
ln -sf $BASE/model.onnx model.onnx; ln -sf $BASE/model.onnx.data model.onnx.data
for m in inferencia_jetson calcular_metricas_y_fe medir_potencia_por_precision; do md5sum "$(PRIMERO $DIC/$m.py $BASE/$m.py)"; done > logs/md5_programas.txt

echo "== $(date) 1/7 compilar INT8 percentil + FP16"
python3 02_build_int8_fp16.py --algo percentile --calib $BASE/calibracion_int8_npy --tag $TAG > logs/build_$TAG.txt 2>&1
[ -s $NUEVO ] || { echo "HA FALLADO LA COMPILACION:"; tail -15 logs/build_$TAG.txt; exit 1; }
tail -1 logs/build_$TAG.txt
echo "tacticas descartadas por memoria: $(grep -c 'Try decreasing the workspace size' logs/build_$TAG.txt) (diciembre: 21)"
cmp -s calib_$TAG.cache $DIC/calib_orig_percentil.cache && echo "calibracion identica a la de diciembre" || echo "calibracion distinta de la de diciembre (o no esta su cache)"

echo "== $(date) 2/7 precision de cada capa"
$TRTEXEC --loadEngine=$NUEVO --dumpLayerInfo --exportLayerInfo=capas_int8_$TAG.json --buildOnly > logs/capas_$TAG.txt 2>&1
python3 "$(PRIMERO $BASE/analizar_capas_engine.py $DIC/analizar_capas_engine.py)" --detalle capas_int8_$TAG.json > logs/reparto.txt 2>&1
tail -8 logs/reparto.txt
sleep ${PAUSA:-120}   # que la placa vuelva a reposo antes de medir potencia

echo "== $(date) 3/7 potencia (50 volumenes por motor)"
python3 07_potencia.py medir "$T20" $MOTORES > logs/potencia_medir.txt 2>&1
python3 07_potencia.py analizar tegrastats_dic.log > logs/potencia_analizar.txt 2>&1; tail -7 logs/potencia_analizar.txt

echo "== $(date) 4/7 latencia"
for par in $MOTORES; do tag=${par%%=*}
  $TRTEXEC --loadEngine=${par#*=} --iterations=200 --warmUp=1000 --avgRuns=100 > logs/lat_$tag.txt 2>&1
  echo "$tag: $(grep -m1 'GPU Compute Time' logs/lat_$tag.txt)"; done

echo "== $(date) 5/7 segmentar los 848 volumenes de test"
python3 03_segmentar.py $DATOS/imagesVal_3D $TAG > logs/segmentar.txt 2>&1; tail -2 logs/segmentar.txt
echo "errores: $(grep -c ERROR logs/segmentar.txt)"
echo "== $(date) 6/7 Dice y FE"
python3 04_metricas.py $DATOS/labelsVal_3D $TAG > logs/metricas.txt 2>&1; tail -12 logs/metricas.txt
RESULT() { tar czf resultados_int8_fp16.tar.gz logs *.csv *.json *.cache tegrastats_dic.log registro.txt 2>/dev/null; }
RESULT; tar czf segmentaciones_int8_fp16.tar.gz segmentaciones_int8_$TAG $NUEVO

echo "== $(date) 7/7 tiempo por estudio (20 pacientes, tres motores)"
python3 05_timing.py "$T20" $MOTORES > logs/timing20.txt 2>&1; tail -3 logs/timing20.txt
echo "== $(date) FIN"; RESULT; ls -la *.tar.gz
