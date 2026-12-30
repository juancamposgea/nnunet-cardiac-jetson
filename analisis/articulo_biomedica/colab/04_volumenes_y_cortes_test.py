# Volumen de cada estructura en los 848 instantes de test, con el modelo DEFINITIVO (nnUNet_Data_2, septiembre)
from google.colab import drive; drive.mount('/content/drive')
import os, glob, shutil, numpy as np, nibabel as nib, pandas as pd
BASE = '/content/drive/MyDrive/TFG_CORAZON'; D2 = f'{BASE}/nnUNet_Data_2'
PRED = f'{D2}/nnUNet_results_2/Dataset001_Corazon/predicciones_val_3D'; LAB = f'{D2}/nnUNet_raw_2/Dataset001_Corazon/labelsVal_3D'
for o, d in ((PRED, '/content/pred'), (LAB, '/content/lab')):
    if not os.path.isdir(d): shutil.copytree(o, d)
lee = lambda r: np.rint(np.asanyarray(nib.load(r).dataobj)).astype(np.uint8)
N = {1: 'VI', 2: 'MIO', 3: 'VD'}; vol, cor = [], []
for r in sorted(glob.glob('/content/pred/*.nii.gz')):
    c = os.path.basename(r)[:-7]; p, t = c.split('_t'); P = lee(r); v = float(np.prod(nib.load(r).header.get_zooms()[:3])) / 1000
    vol.append({'paciente': p, 'instante': int(t), **{f'vol_{N[k]}_ml': (P == k).sum() * v for k in N}})
    G = lee(f'/content/lab/{c}.nii.gz')
    if G.any():
        for z in range(P.shape[2]):
            for k in N:
                a, b = P[..., z] == k, G[..., z] == k
                cor.append({'paciente': p, 'instante': int(t), 'corte': z, 'n_cortes': P.shape[2], 'clase': N[k], 'n_modelo': a.sum(), 'n_experto': b.sum(), 'n_comun': (a & b).sum(), 'ml_voxel': v})
vol, cor = pd.DataFrame(vol), pd.DataFrame(cor)
vol.to_csv(f'{BASE}/volumenes_modelo_sep.csv', index=False); cor.to_csv(f'{BASE}/cortes_modelo_sep.csv', index=False)
g = vol[vol.paciente == 'C8J7L5'].vol_VI_ml
print(len(vol), 'volumenes |', cor.groupby(['paciente', 'instante']).ngroups, 'instantes anotados')
print(f'Comprobacion C8J7L5: VTD {g.max():.1f} (debe dar 60.8) | VTS {g.min():.1f} (debe dar 20.5)')
