# nnunet-cardiac-jetson

*English version: [README.md](README.md).*

Código y registros del trabajo **«Despliegue y cuantización de un modelo nnU-Net de segmentación cardiaca en GPU embebidas NVIDIA Jetson: caracterización a nivel de sistema de la exactitud, el tiempo y la energía»** (artículo en preparación).

Contiene además el análisis de un segundo artículo sobre el mismo modelo, **«Fracción de eyección automática en cine-resonancia cardiaca multicéntrica con nnU-Net 2D: concordancia con el experto y origen del error»** (en preparación), en [`analisis/articulo_biomedica`](analisis/articulo_biomedica/README.md).

Un nnU-Net v2 2D entrenado sobre M&Ms segmenta cine-resonancia cardiaca (ventrículo izquierdo, miocardio y ventrículo derecho). Se exporta a ONNX y se despliega con TensorRT en FP32, FP16 e INT8 sobre una Jetson Orin Nano y una Jetson Xavier NX, comparando con una Tesla T4 en la nube (Google Colab). Se mide calidad frente al experto (Dice y fracción de eyección), tiempo por estudio completo y energía.

## Contenido

```
colab/        Notebook de entrenamiento, predicción de referencia, exportación a ONNX,
              validaciones A y B, selección de cohortes y tiempos en la T4.
              Incluye el trainer de 250 épocas y el script del reparto 120/30 por paciente.
jetson/       Pipeline autónomo de inferencia, sin nnU-Net (TensorRT; PyTorch solo para la memoria de
              GPU; NumPy, SciPy y NiBabel en el anfitrión), compilación del
              motor INT8, segmentación de las cohortes, análisis de capas, perfil por capa
              y medida de potencia. Versiones de la Xavier NX, válidas también en la Orin.
  variantes_orin/        Los cinco scripts tal como se ejecutaron en la Orin Nano.
  calibracion_dic2026/   Comparación de calibradores INT8 en la Xavier NX
                         (entropía, MinMax, percentil y otros datos de calibración).
  int8_fp16_dic2026/     INT8 percentil con FP16 habilitado en la Xavier NX.
analisis/     Métricas y fracción de eyección, análisis pareado INT8, bootstrap por paciente
              (Tabla 6) y análisis de calibradores.
  figuras/               Scripts y datos para regenerar las figuras del artículo (rótulos en inglés).
  simulacion_umbrales/   Simulación en CPU de los umbrales de calibración INT8 (Tabla 12).
  memoria_electronica/   Figuras y cálculos de la memoria del TFG de Ingeniería Electrónica.
  articulo_biomedica/    Análisis y figuras del segundo artículo (fracción de eyección).
registros/    Registros de medida: tegrastats, tiempos por etapa (JSON), perfiles y capas
              de los motores (trtexec), métricas por instante y por paciente (CSV).
  orin/                  Orin Nano.
  xavier/oct2026/        Xavier NX, campañas principales.
  xavier/dic2026/        Xavier NX, calibradores y repetición de tiempos.
  xavier/dic2026_int8_fp16/  Xavier NX, INT8 percentil con FP16 habilitado.
  colab_dic2026/         Comparación del pipeline con nnU-Net (checkpoint, espejo, correcciones).
  analisis_dic2026/      Resúmenes del análisis de calibradores.
cohortes/     Pacientes de las cohortes de test (32), calibración (20), tiempo (20) y cribado (136)
              y del reparto de entrenamiento y validación (120 + 30), con su partición de M&Ms,
              fabricante y centro.
```

El modelo ONNX se publica en una *Release* del repositorio, porque supera el límite de tamaño de GitHub para un archivo. Las cachés de calibración INT8 están junto a los registros de cada placa: la de la Orin Nano en `registros/orin/calibracion_int8_orin_trt103.cache`, la de la Xavier NX usada en el artículo (entropía) en `registros/xavier/oct2026/calibracion_int8.cache`, y las de la comparación de calibradores (MinMax, percentil y las dos variantes de datos con entropía) en `registros/xavier/dic2026/`. Los motores `.engine` no se incluyen porque dependen de la placa y de la versión de TensorRT, y hay que compilarlos en cada una.

## Datos

Los datos proceden del reto [M&Ms](https://www.ub.edu/mnms/) (Campello *et al.*, IEEE TMI 2021) y se descargan de su fuente, aceptando su acuerdo de uso. Ese acuerdo no permite redistribuir ninguna parte del conjunto, así que este repositorio no contiene imágenes, anotaciones ni máscaras predichas: solo métricas por paciente e identificadores. Las figuras cualitativas (`analisis/figuras/scripts/f5.py`) necesitan los NIfTI de M&Ms, que se indican con las variables `MMS_NIFTI` y `MASCARAS_XAVIER`.

Nomenclatura: la cohorte de test del artículo es la partición pública `Validation` de M&Ms (32 de sus 34 estudios); las cohortes de calibración y de tiempo salen de la partición `Testing`, barajada con semilla 42. La cohorte de cribado del segundo artículo es la partición `Testing` completa (136 estudios), así que contiene a esos 40 pacientes.

## Entornos

| | Tesla T4 | Jetson Orin Nano | Jetson Xavier NX |
|---|---|---|---|
| Software | Google Colab, PyTorch, nnU-Net v2 | Jetson Linux 36.4.7, TensorRT 10.3 | JetPack 5.1.6, TensorRT 8.5.2.2 |
| Modo | — | 25 W, `jetson_clocks` | MODE_20W_6CORE, `jetson_clocks` |

`registros/orin/pip_freeze_orin.txt` y `tensorrt_paquetes_orin.txt` recogen los paquetes de la Orin; `registros/xavier/oct2026/jetson_clocks_show.txt`, los relojes de la Xavier.

## Reproducción

1. **Colab** (`colab/entrenamiento_y_referencia.ipynb`): descarga de M&Ms, conversión a instantes 3D, entrenamiento, predicción de referencia, exportación a ONNX, validaciones A y B, y selección de las cohortes de calibración y de tiempo. Cada sección indica sus requisitos.
2. **Jetson**: compilación de los motores en la placa, segmentación de las cohortes y medidas de tiempo, capas, perfil y potencia. El uso de cada script está en su cabecera.
3. **Análisis**: `analisis/calcular_metricas_y_fe.py` sobre las máscaras de cada motor; `analisis/bootstrap_por_paciente.py` reproduce los intervalos de la Tabla 6 a partir de `registros/`.
4. **Figuras**: `python3 analisis/figuras/scripts/f1.py` (y `f2.py`, `f3.py`, `f5.py`, `f6.py`) escribe los PDF en `analisis/figuras/salida/`. Requiere numpy, scipy, matplotlib, Pillow y la fuente TeX Gyre Pagella.
5. **Memoria del TFG**: los programas de `analisis/memoria_electronica/scripts/` dibujan sus figuras y repiten sus cálculos. El uso está en `analisis/memoria_electronica/LEEME.md`.
6. **Segundo artículo**: `analisis/articulo_biomedica/README.md` (en inglés) describe sus scripts y lo que hay que obtener de M&Ms para ejecutarlos.

## Licencia

Código bajo licencia MIT (ver `LICENSE`). El uso de los datos de M&Ms se rige por su propio acuerdo de uso.
