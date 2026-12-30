# CELDA 2B. Continua donde se quedo la celda 2 (no repite el control)
for p in copia:
    a = nib.load(imagen(p, 'Testing'))
    g = nib.load(glob.glob(f'{MNM}/Testing/{p}/{p}_sa_gt.nii*')[0])
    va, vg = [np.linalg.svd(x.affine[:3, :3], compute_uv=False).round(3).tolist() for x in (a, g)]
    print(f'{p}: {a.shape} | voxel imagen {va} | anotacion {vg}', '' if np.allclose(va, vg, atol=0.01) else '<-- DISTINTO')
    assert a.shape == g.shape, f'{p}: la copia no tiene la forma de su anotacion'

hecho = lambda p: os.path.exists(f'{PRED}/{p}.ok')
pend = [p for p in pacs if not hecho(p)]
print(len(pacs), 'pacientes |', len(pend), 'pendientes')
t0 = time.time()
for i in range(0, len(pend), 8):
    b = pend[i:i + 8]
    m = predecir(b, 'Testing')
    for r in m: shutil.copy(r, PRED)
    for p in b: open(f'{PRED}/{p}.ok', 'w').close()
    h = i + len(b)
    resta = (time.time() - t0) / h * (len(pend) - h) / 60
    print(f'{len(pacs) - len(pend) + h}/{len(pacs)} pacientes | {len(m)} volumenes | faltan unos {resta:.0f} min')
print('TERMINADO:', len(glob.glob(f'{PRED}/*.nii.gz')), 'mascaras (deben ser 3756)')
