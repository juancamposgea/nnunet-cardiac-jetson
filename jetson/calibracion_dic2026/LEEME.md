# Xavier NX - experimentos de calibracion INT8 (9 dic 2026)

Todo se ejecuta en una carpeta NUEVA de la Xavier: /mnt/ssd/juan/despliegue/dic2026
No se toca ningun fichero de /mnt/ssd/juan/despliegue (engines, caches, segmentaciones ni CSV anteriores).

## Paso 0 (hecho): la calibracion original NO esta deformada
Cociente x/y de los 235 cortes originales: 0.74-1.41 en los 20 pacientes, sin diferencia entre
cabeceras buenas y defectuosas (mismo rango que cortes bien remuestreados: 0.71-1.30).

## Que se compara (cada fila cambia un solo factor)
| Engine (tag)    | Calibrador                            | Datos de calibracion |
|-----------------|---------------------------------------|----------------------|
| (articulo)      | Entropy                               | original: 20 pacientes, t00, 235 cortes |
| orig_minmax     | IInt8MinMaxCalibrator                 | original |
| orig_percentil  | IInt8LegacyCalibrator, cuantil 0.9999 | original |
| v2_entropy      | IInt8EntropyCalibrator2               | v2: mismos 20 pacientes, parches de ventana deslizante (313) |
| v3_entropy      | IInt8EntropyCalibrator2               | v3: proporcion de fabricantes como el test |

- v3: test-32 = Siemens 4 / Philips 10 / GE 10 / Canon 8. Escalado a 20 -> 3 / 6 / 6 / 5.
  Respecto al original (2 / 6 / 8 / 4): se quitan los 2 GE ultimos por orden alfabetico (R8V0Y4, V4W8Z5)
  y se anaden el primer Siemens (B5F8L9) y el primer Canon (B9G4U2) por orden alfabetico del conjunto
  sin anotar que no estan en test-32, timing-20 ni en la calibracion original. Ambos con cabecera correcta.
- Los parches son los 320x320 que genera la ventana deslizante del despliegue (mismo relleno y pasos).

## Ficheros
00_comprobar.py           cociente de gradientes x/y por paciente (deteccion de cortes estirados)
01_generar_calibracion.py NIfTI -> parches .npy de calibracion
02_build_int8.py          ONNX -> engine INT8 (entropy / minmax / percentile), cache propia
03_segmentar.py           segmenta imagesVal_3D -> segmentaciones_int8_<tag>/
04_metricas.py            Dice y FE con calcular_metricas_y_fe.py sin cambios
lanzar_todo.sh            pasos 1-6 seguidos con nohup
calib_nifti.tar           calib_nifti/ (20 NIfTI originales) + calib_nifti_v3/ (20 NIfTI v3)
