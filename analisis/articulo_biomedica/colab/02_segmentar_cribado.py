# CELDA 2. Segmentar los 136 pacientes de Testing. Guarda en Drive cada 8 pacientes: si se corta, repite celda 1 y celda 2 y sigue donde iba
import os, glob, shutil, subprocess, time, numpy as np, nibabel as nib
MNM = f'{BASE}/Dataset_Corazon_MMs/MnM'; PRED = f'{D2}/nnUNet_results_2/Dataset001_Corazon/predicciones_testing_3D'; os.makedirs(PRED, exist_ok=True)
lee = lambda r: np.rint(np.asanyarray(nib.load(r).dataobj)).astype(np.uint8)

def imagen(p, particion):
    # Resonancia 4D original; si falta en su carpeta, la copia comprimida que se hizo en junio (imagesTs)
    for r in (f'{MNM}/{particion}/{p}/{p}_sa.nii', f'{MNM}/{particion}/{p}/{p}_sa.nii.gz', f'{D2}/nnUNet_raw_2/Dataset001_Corazon/imagesTs/{p}_0000.nii.gz', f'{BASE}/nnUNet_Data/Dataset001_Corazon/imagesTs/{p}_0000.nii.gz'):
        if os.path.exists(r): return r

def convertir(p, particion, dest):
    # 4D -> un volumen 3D por instante, con la misma cabecera corregida que en los 32 de test
    im = nib.load(imagen(p, particion)); s = np.linalg.svd(im.affine[:3, :3], compute_uv=False); xy, z = float(s.min()), float(s.max())
    assert z > xy and im.shape[2] < min(im.shape[:2]), f'{p}: revisar cabecera, forma {im.shape}, tamanos {s}'
    x = im.get_fdata(dtype=np.float32)
    for t in range(x.shape[3]): nib.save(nib.Nifti1Image(x[..., t], np.diag([xy, xy, z, 1.0])), f'{dest}/{p}_t{t:02d}_0000.nii.gz')
    return x.shape[3]

def predecir(pacs, particion):
    ent, sal = '/content/ent', '/content/sal'
    for d in (ent, sal): shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    n = sum(convertir(p, particion, ent) for p in pacs)
    r = subprocess.run(['nnUNetv2_predict', '-i', ent, '-o', sal, '-d', '001', '-c', '2d', '-f', '0', '-tr', TR, '-chk', 'checkpoint_final.pth', '-npp', '2', '-nps', '2'], capture_output=True, text=True)
    m = sorted(glob.glob(f'{sal}/*.nii.gz'))
    if r.returncode or len(m) != n: print(r.stdout[-1500:], r.stderr[-3000:]); raise RuntimeError(f'nnU-Net ha fallado: {len(m)} mascaras de {n}')
    return m

# Control: un paciente de test ya segmentado en septiembre tiene que salir igual
c = 'C8J7L5'; V, dif = [], 0; REF = f'{D2}/nnUNet_results_2/Dataset001_Corazon/predicciones_val_3D'
for r in predecir([c], 'Validation'):
    a, b = lee(r), lee(f'{REF}/{os.path.basename(r)}'); dif += int((a != b).sum()); V.append((a == 1).sum() * float(np.prod(nib.load(r).header.get_zooms()[:3])) / 1000)
print(f'Control {c}: VTD {max(V):.1f} (60.8) | VTS {min(V):.1f} (20.5) | voxeles distintos de septiembre: {dif}')
assert abs(max(V) - 60.8) < 0.5 and abs(min(V) - 20.5) < 0.5, 'El control no coincide'

pacs = sorted(p for p in os.listdir(f'{MNM}/Testing') if os.path.isdir(f'{MNM}/Testing/{p}'))
# Repaso previo: que no falte ninguna imagen ni anotacion, y que las copias tengan la forma de su anotacion
falta = [p for p in pacs if imagen(p, 'Testing') is None or not glob.glob(f'{MNM}/Testing/{p}/{p}_sa_gt.nii*')]; copia = [p for p in pacs if p not in falta and 'imagesTs' in imagen(p, 'Testing')]
print('Sin imagen o sin anotacion:', falta, '| imagen tomada de la copia:', copia); assert not falta, 'Revisar antes de seguir'
for p in copia:
    a, g = nib.load(imagen(p, 'Testing')), nib.load(glob.glob(f'{MNM}/Testing/{p}/{p}_sa_gt.nii*')[0]); t = [np.linalg.svd(x.affine[:3, :3], compute_uv=False).round(3).tolist() for x in (a, g)]
    print(f'  {p}: forma {a.shape} | voxel imagen {t[0]} | voxel anotacion {t[1]}'); assert a.shape == g.shape, f'{p}: la copia no tiene la forma de su anotacion'
hecho = lambda p: os.path.exists(f'{PRED}/{p}.ok'); pend = [p for p in pacs if not hecho(p)]; print(len(pacs), 'pacientes |', len(pend), 'pendientes'); t0 = time.time()
for i in range(0, len(pend), 8):
    b = pend[i:i + 8]; m = predecir(b, 'Testing')
    for r in m: shutil.copy(r, PRED)
    for p in b: open(f'{PRED}/{p}.ok', 'w').close()
    h = i + len(b); print(f'{len(pacs) - len(pend) + h}/{len(pacs)} pacientes | {len(m)} volumenes | faltan unos {(time.time() - t0) / h * (len(pend) - h) / 60:.0f} min')
print('TERMINADO:', len(glob.glob(f'{PRED}/*.nii.gz')), 'mascaras (deben ser 3756)')
