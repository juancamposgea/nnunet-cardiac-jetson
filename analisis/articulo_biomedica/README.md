# Automatic ejection fraction with a 2D nnU-Net: agreement with the expert and sources of error

Code of the manuscript **"Automatic Ejection Fraction from Multicenter Cardiac Cine-MRI with a 2D nnU-Net: Expert Agreement and Sources of Error"** (in preparation). It evaluates the network trained in `colab/`, run in Google Colab with the official nnU-Net predictor, on the 32 test patients and on the 136 patients of the M&Ms `Testing` partition (screening cohort).

Code comments and column names are in Spanish; the figures and the supplementary tables are produced in English.

## Contents

```
scripts/
  datos_articulo.py            Loads the tables and holds the calculations shared by the rest.
  cifras_articulo.py           Prints the authors' own figures quoted in the article.
  figs_1.py, figs_2.py         Figures 1 to 5, and 6 to 10 and A1.
  estilo_articulo.py           Style of the figures.
  tablas_suplementarias.py     Supplementary Tables S1 to S3.
colab/                         Colab cells, in order. They run on the authors' Google Drive layout.
  01_preparar.py               Installs nnU-Net and copies the trained model.
  02_segmentar_cribado.py      Segments the 136 screening studies (02b resumes an interrupted run).
  03_evaluar_cribado.py        Compares them with the expert annotation.
  04_volumenes_y_cortes_test.py  The same for the 32 test patients.
  05_hausdorff.py              Distances between borders.
datos/
  volumenes_modelo_sep.csv, volumenes_modelo_testing.csv
                               Volume of each structure given by the model in every frame (test, screening).
  hausdorff_por_instante.csv   Dice and distances per patient, phase and structure.
  epocas.json, summary_validacion_fold0.json
                               Training curves and mean validation metrics.
```

The training code is in `colab/` and the patient lists in `cohortes/`, both at the root of the repository: `cohorte_test_32.csv`, `cohorte_cribado_136.csv` and `reparto_entrenamiento_validacion_150.csv` (120 training and 30 validation patients).

## What is not included

The M&Ms terms of use do not allow any part of the dataset to be redistributed. After downloading it from its [source](https://www.ub.edu/mnms/), three environment variables give the location of what is missing:

| Variable | Content | Needed for |
|---|---|---|
| `MMS_INFO` | `211230_MnMs_Dataset_information_diagnosis_opendataset.csv`, part of M&Ms | All the scripts |
| `CORTES` | Folder with `cortes_modelo_sep.csv` and `cortes_modelo_testing.csv`: voxels per slice of the model, of the expert and common to both. Cells 04 and 03 create them | All the scripts |
| `NIFTI_CASOS` | Folder with the image, annotation and mask of the cases drawn, as `img_`, `exp_` and `mod_` + `<patient>_t<frame>.nii.gz` | Figures 1 and 7 |

## Use

```
export MMS_INFO=/path/211230_MnMs_Dataset_information_diagnosis_opendataset.csv
export CORTES=/path/tables
export NIFTI_CASOS=/path/nifti        # optional: without it, Figures 1 and 7 are skipped
python3 scripts/cifras_articulo.py
python3 scripts/figs_1.py
python3 scripts/figs_2.py
python3 scripts/tablas_suplementarias.py
```

The figures and tables are written to `salida/` (another folder can be given with `SALIDA`). Requirements: numpy, pandas, matplotlib, nibabel and the TeX Gyre Pagella font. The bootstrap uses 20,000 resamples of patients and seed 42.
