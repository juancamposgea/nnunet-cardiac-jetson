# nnunet-cardiac-jetson

*Versión en español: [LEEME.md](LEEME.md).*

Code and measurement logs for **"Deployment and Quantization of an nnU-Net Cardiac Segmentation Model on NVIDIA Jetson Embedded GPUs: A System-Level Characterization of Accuracy, Time and Energy"** (manuscript in preparation).

It also holds the analysis of a second manuscript on the same model, **"Automatic Ejection Fraction from Multicenter Cardiac Cine-MRI with a 2D nnU-Net: Expert Agreement and Sources of Error"** (in preparation), in [`analisis/articulo_biomedica`](analisis/articulo_biomedica/README.md).

A 2D nnU-Net v2 trained on M&Ms segments cardiac cine-MRI (left ventricle, myocardium and right ventricle). It is exported to ONNX and deployed with TensorRT in FP32, FP16 and INT8 on a Jetson Orin Nano and a Jetson Xavier NX, and compared with a cloud Tesla T4 (Google Colab). The measurements cover quality against the expert annotation (Dice and ejection fraction), time per complete study and energy.

Folder names, code comments and log messages are in Spanish; the figures of the article are produced with English labels.

## Contents

```
colab/        Training notebook, reference prediction, ONNX export, validations A and B,
              cohort selection and timing on the T4. Includes the 250-epoch trainer and
              the script for the patient-level 120/30 split.
jetson/       Standalone inference pipeline, without nnU-Net (TensorRT; PyTorch only for GPU
              memory; NumPy, SciPy and NiBabel on the host), INT8 engine compilation,
              segmentation of the cohorts, layer analysis, per-layer profile and power
              measurement. Xavier NX versions, also valid on the Orin Nano.
  variantes_orin/        The five scripts exactly as run on the Orin Nano.
  calibracion_dic2026/   Comparison of INT8 calibrators on the Xavier NX
                         (entropy, MinMax, percentile and other calibration data).
  int8_fp16_dic2026/     Percentile INT8 with FP16 enabled on the Xavier NX.
analisis/     Metrics and ejection fraction, paired INT8 analysis, patient-level bootstrap
              (Table 6) and calibrator analysis.
  figuras/               Scripts and data to regenerate the figures of the article.
  simulacion_umbrales/   CPU simulation of the INT8 calibration thresholds (Table 12).
  memoria_electronica/   Figures and calculations of the bachelor's thesis (in Spanish).
  articulo_biomedica/    Analysis and figures of the second manuscript (ejection fraction).
registros/    Measurement logs: tegrastats, stage times (JSON), engine profiles and layers
              (trtexec), per-frame and per-patient metrics (CSV).
  orin/                  Orin Nano.
  xavier/oct2026/        Xavier NX, main campaigns.
  xavier/dic2026/        Xavier NX, calibrators and repeated timing.
  xavier/dic2026_int8_fp16/  Xavier NX, percentile INT8 with FP16 enabled.
  colab_dic2026/         Comparison of the pipeline with nnU-Net (checkpoint, mirroring, corrections).
  analisis_dic2026/      Summaries of the calibrator analysis.
cohortes/     Patients in the test (32), calibration (20), timing (20) and screening (136) cohorts
              and in the training and validation split (120 + 30), with their M&Ms partition,
              vendor and center.
```

The ONNX model is published in a *Release* of this repository, because it exceeds GitHub's size limit for a single file. The INT8 calibration caches are next to the logs of each board: that of the Orin Nano in `registros/orin/calibracion_int8_orin_trt103.cache`; that of the Xavier NX used in the article (entropy) in `registros/xavier/oct2026/calibracion_int8.cache`; and those of the calibrator comparison (MinMax, percentile and the two entropy variants with other data) in `registros/xavier/dic2026/`. The `.engine` files are not included because they depend on the board and on the TensorRT version, and must be compiled on each one.

## Data

The data come from the [M&Ms](https://www.ub.edu/mnms/) challenge (Campello *et al.*, IEEE TMI 2021) and must be downloaded from their source after accepting its terms of use. Those terms do not allow any part of the dataset to be redistributed, so this repository contains no images, annotations or predicted masks: only per-patient metrics and identifiers. The qualitative figures (`analisis/figuras/scripts/f5.py`) need the M&Ms NIfTI files, whose location is given with the variables `MMS_NIFTI` and `MASCARAS_XAVIER`.

Naming: the test cohort of the article is the public `Validation` partition of M&Ms (32 of its 34 studies); the calibration and timing cohorts are taken from the `Testing` partition, shuffled with seed 42. The screening cohort of the second manuscript is the whole `Testing` partition (136 studies), so it contains those 40 patients.

## Environments

| | Tesla T4 | Jetson Orin Nano | Jetson Xavier NX |
|---|---|---|---|
| Software | Google Colab, PyTorch, nnU-Net v2 | Jetson Linux 36.4.7, TensorRT 10.3 | JetPack 5.1.6, TensorRT 8.5.2.2 |
| Mode | — | 25 W, `jetson_clocks` | MODE_20W_6CORE, `jetson_clocks` |

`registros/orin/pip_freeze_orin.txt` and `tensorrt_paquetes_orin.txt` list the packages of the Orin Nano; `registros/xavier/oct2026/jetson_clocks_show.txt`, the clocks of the Xavier NX.

## Reproduction

1. **Colab** (`colab/entrenamiento_y_referencia.ipynb`): M&Ms download, conversion to 3D frames, training, reference prediction, ONNX export, validations A and B, and selection of the calibration and timing cohorts. Each section states its requirements.
2. **Jetson**: engine compilation on the board, segmentation of the cohorts and measurement of time, layers, profile and power. The usage of each script is given in its header.
3. **Analysis**: `analisis/calcular_metricas_y_fe.py` on the masks of each engine; `analisis/bootstrap_por_paciente.py` reproduces the intervals of Table 6 from `registros/`.
4. **Figures**: `python3 analisis/figuras/scripts/f1.py` (and `f2.py`, `f3.py`, `f5.py`, `f6.py`) writes the PDF files to `analisis/figuras/salida/`. It requires numpy, scipy, matplotlib, Pillow and the TeX Gyre Pagella font.
5. **Bachelor's thesis**: the scripts in `analisis/memoria_electronica/scripts/` draw its figures, with Spanish labels, and repeat its calculations. Their usage is described in `analisis/memoria_electronica/LEEME.md` (in Spanish).
6. **Second manuscript**: `analisis/articulo_biomedica/README.md` describes its scripts and what must be obtained from M&Ms to run them.

## License

Code under the MIT license (see `LICENSE`). The use of the M&Ms data is governed by its own terms of use.
