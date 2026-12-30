# Figuras y cálculos de la memoria de Electrónica

Programas con los que se han hecho las figuras y los cálculos propios de la memoria del TFG de Ingeniería Electrónica Industrial y Automática «Despliegue y cuantización de un modelo nnU-Net para el cálculo de la Fracción de Eyección cardiaca en dispositivos edge NVIDIA Jetson» (Universidad Politécnica de Cartagena). Las figuras del artículo están en `analisis/figuras`.

## Uso

```
python3 analisis/memoria_electronica/scripts/fig_5_4_dice.py
```

Cada programa lee `registros/`, `analisis/figuras/datos/` y `datos/`, y escribe en `analisis/memoria_electronica/salida/`. Otros argumentos, en la cabecera de cada uno. Requieren numpy, scipy, pandas y matplotlib; los que leen imágenes, también nibabel. La memoria usa la letra Caladea: sin ella, matplotlib avisa y usa otra.

## Figuras

El nombre del fichero lleva el número de la figura. Seis programas dibujan dos:

| Programa | Figuras |
|---|---|
| `figs_cap1.py` | 1.1 y 1.2 |
| `figs_cap2.py` | 2.1 y 2.2 |
| `fig_5_4_dice.py` | 5.4 y 5.5 |
| `fig_5_7_fe.py` | 5.7 y 5.8 |
| `fig_5_15_modelo.py` | 5.15 y 5.16 |
| `fig_5_18_energia.py` | 5.18 y 5.19 |

`tablas_apendice_B.py` genera las tres tablas del Apéndice B.

No están la Figura 4.4 ni la A.1, que son fotografías de la placa con rótulos.

## Cálculos

| Programa | Qué calcula | Sección | Resultado |
|---|---|---|---|
| `cuenta_onnx.py` | Operaciones, parámetros y MAC de la red | 4.1 | Por pantalla |
| `activaciones_calibracion.py` | Valores de cada capa en los cortes de calibración y cuántos recorta cada calibrador | 4.7 | `datos/activaciones.npz` (histogramas) |
| `sim_calibradores.py` | Simulación de los umbrales de cada calibrador en cinco volúmenes | 5.6 | `datos/sim_calibradores.csv` |
| `sim_sensibilidad.py` | Dice que se pierde al recortar una sola activación | 5.7 | `datos/sim_sensibilidad.csv` |
| `sim_variantes.py` | Recorte solo en las capas que cada variante mixta ejecuta en INT8 | 5.7 | `datos/sim_variantes.csv` |
| `sim_preprocesado.py` | Tiempo de cada paso del preprocesado y remuestreo corte a corte | 6.4 | `datos/sim_preprocesado.csv` |

La simulación con los 32 pacientes de test está en `analisis/simulacion_umbrales`. Las simulaciones requieren onnx, onnxruntime y el modelo ONNX, que se publica en la *Release* `modelo-v1`.

`datos/reparto_capas_mixto.csv` es la precisión de cada capa en las variantes mixtas de la Orin Nano, y `datos/nnUNetPlans.json`, el plan con el que nnU-Net construyó la red.

## Imágenes de M&Ms

El acuerdo de uso de M&Ms no permite redistribuir imágenes, anotaciones ni máscaras, así que no se incluyen. Las necesitan cuatro figuras (4.9, 5.6, 5.9 y 5.11) y todos los cálculos salvo `cuenta_onnx.py`. Quien tenga acceso a los datos puede indicar la carpeta con la variable `MATERIAL_MMS` en las figuras y como argumento en los cálculos:

```
MATERIAL_MMS/
  nifti/             img_<paciente>_t<instante>.nii.gz (imagen) y lab_<paciente>_t<instante>.nii.gz (anotación)
  mascaras_xavier/   segmentaciones_fp32/, segmentaciones_fp16/ y segmentaciones_int8/, con <paciente>_t<instante>.nii.gz
```

`activaciones_calibracion.py` y `sim_preprocesado.py` leen en su lugar los volúmenes que se les indiquen.

La Figura 5.11 necesita además `sim_calibradores.npz`, que genera `sim_calibradores.py` y que tampoco se incluye porque contiene máscaras. Esas cuatro figuras muestran imágenes de pacientes: no se deben publicar sin el permiso por escrito de los autores de M&Ms.
