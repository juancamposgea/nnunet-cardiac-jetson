# DISTANCIAS ENTRE CONTORNOS (Hausdorff). Colab, sin GPU. Solo lee las mascaras que ya estan en Drive y crea un CSV nuevo
import os, glob, numpy as np, nibabel as nib, pandas as pd
from scipy.ndimage import binary_erosion, generate_binary_structure, distance_transform_edt
if not os.path.isdir('/content/drive/MyDrive'):
    from google.colab import drive; drive.mount('/content/drive')
BASE = globals().get('BASE_PRUEBA', '/content/drive/MyDrive/TFG_CORAZON')
RES = f'{BASE}/nnUNet_Data_2/nnUNet_results_2/Dataset001_Corazon'; MNM = f'{BASE}/Dataset_Corazon_MMs/MnM'
GRUPOS = {'test': (f'{RES}/predicciones_val_3D', 'Validation', 32), 'cribado': (f'{RES}/predicciones_testing_3D', 'Testing', 136)}
N = {1: 'VI', 2: 'MIO', 3: 'VD'}; SAL = f'{BASE}/hausdorff_por_instante.csv'
lee = lambda r: np.rint(np.asanyarray(nib.load(r).dataobj)).astype(np.uint8)
info = pd.read_csv(glob.glob(f'{BASE}/**/211230*opendataset.csv', recursive=True)[0]).set_index('External code')

def distancias(a, b, mm):
    # Distancias en mm de cada borde al otro. Mismas definiciones que la libreria medpy, la del reto M&Ms
    w = np.argwhere(a | b); s = tuple(slice(i, j + 1) for i, j in zip(w.min(0), w.max(0)))
    a, b = np.pad(a[s], 1), np.pad(b[s], 1); e = generate_binary_structure(a.ndim, 1)
    A, B = a & ~binary_erosion(a, e), b & ~binary_erosion(b, e)
    return distance_transform_edt(~B, sampling=mm)[A], distance_transform_edt(~A, sampling=mm)[B]

filas = []
for grupo, (pred, part, esperados) in GRUPOS.items():
    pacs = sorted({os.path.basename(r).split('_t')[0] for r in glob.glob(f'{pred}/*_t*.nii.gz')})
    print(f'{grupo}: {len(pacs)} pacientes' + ('' if len(pacs) == esperados else f'  <-- AVISO: deberian ser {esperados}'))
    for k, p in enumerate(pacs):
        g = nib.load(glob.glob(f'{MNM}/{part}/{p}/{p}_sa_gt.nii*')[0]); G4 = np.asanyarray(g.dataobj)
        for fase, t in (('TD', int(info.ED[p])), ('TS', int(info.ES[p]))):
            r = f'{pred}/{p}_t{t:02d}.nii.gz'; P, G = lee(r), np.rint(G4[..., t]).astype(np.uint8); mm = [float(x) for x in nib.load(r).header.get_zooms()[:3]]
            assert P.shape == G.shape and mm[2] == max(mm) and mm[2] > 3, f'{p}: revisar forma {P.shape} {G.shape} o voxel {mm}'
            for c, n in N.items():
                a, b = P == c, G == c; f = {'cohorte': grupo, 'paciente': p, 'fabricante': info.VendorName[p], 'fase': fase, 'clase': n, 'mm_plano': mm[0], 'mm_corte': mm[2], 'dice': 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)}
                if a.any() and b.any():
                    x, y = distancias(a, b, mm); f.update(hd=max(x.max(), y.max()), hd95=np.percentile(np.hstack((x, y)), 95), assd=np.hstack((x, y)).mean())
                    # Por corte, dentro del plano, solo en los cortes que marcan los dos: quita el efecto de la base y el apex
                    h = [max(u.max(), v.max()) for u, v in (distancias(a[..., z], b[..., z], mm[:2]) for z in range(a.shape[2]) if a[..., z].any() and b[..., z].any())]
                    if h: f.update(hd2d_mediana=np.median(h), hd2d_max=max(h), n_cortes_comunes=len(h))
                filas.append(f)
        if (k + 1) % 20 == 0: print('  ', k + 1, 'de', len(pacs))
d = pd.DataFrame(filas); d.to_csv(SAL, index=False)
print('\nGuardado en', SAL, '|', len(d), 'filas (deben ser 1008) | sin distancia:', int(d.hd.isna().sum()))
print('\nCONTROL, Dice medio (debe dar 0.911 / 0.860 / 0.891 en test y 0.906 / 0.838 / 0.873 en cribado):')
print(d.pivot_table(index='cohorte', columns='clase', values='dice').round(3)[['VI', 'MIO', 'VD']].loc[lambda t: sorted(t.index, reverse=True)].to_string())
print('\nMediana en mm:'); print(d.groupby(['cohorte', 'clase'])[['hd', 'hd95', 'assd', 'hd2d_mediana', 'hd2d_max']].median().round(1).to_string())
print('\nMedia en mm, para comparar con el reto:'); print(d.groupby(['cohorte', 'clase'])[['hd', 'assd']].mean().round(1).to_string())
