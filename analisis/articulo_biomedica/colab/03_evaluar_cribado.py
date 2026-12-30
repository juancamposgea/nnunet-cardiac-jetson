# CELDA 3. Comparar con el experto y guardar las tablas en Drive (no necesita GPU)
import pandas as pd
info = pd.read_csv(glob.glob(f'{BASE}/**/211230*opendataset.csv', recursive=True)[0]).set_index('External code')
N = {1: 'VI', 2: 'MIO', 3: 'VD'}; vol, cor, pac = [], [], []
for k, p in enumerate(pacs):
    f = sorted(glob.glob(f'{PRED}/{p}_t*.nii.gz')); v = float(np.prod(nib.load(f[0]).header.get_zooms()[:3])) / 1000; P = [lee(r) for r in f]
    g = nib.load(glob.glob(f'{MNM}/Testing/{p}/{p}_sa_gt.nii*')[0]); td, ts = int(info.ED[p]), int(info.ES[p])
    assert g.shape == P[0].shape + (len(P),), f'{p}: formas distintas, {g.shape} y {P[0].shape} x {len(P)}'
    for t, a in enumerate(P): vol.append({'paciente': p, 'instante': t, **{f'vol_{N[c]}_ml': (a == c).sum() * v for c in N}})
    E = {}
    for t in (td, ts):
        G = np.rint(np.asarray(g.dataobj[..., t])).astype(np.uint8); E[t] = (G == 1).sum() * v
        for z in range(G.shape[2]):
            for c in N: a, b = P[t][..., z] == c, G[..., z] == c; cor.append({'paciente': p, 'instante': t, 'corte': z, 'n_cortes': G.shape[2], 'clase': N[c], 'n_modelo': a.sum(), 'n_experto': b.sum(), 'n_comun': (a & b).sum(), 'ml_voxel': v})
    V = np.array([(a == 1).sum() * v for a in P])
    pac.append({'paciente': p, 'fabricante': info.VendorName[p], 'centro': info.Centre[p], 'patologia': info.Pathology[p], 'n_instantes': len(P), 'tD_exp': td, 'tS_exp': ts, 'VTD_exp': E[td], 'VTS_exp': E[ts], 'FE_exp': (1 - E[ts] / E[td]) * 100, 'tD_mod': V.argmax(), 'tS_mod': V.argmin(), 'VTD_mod': V.max(), 'VTS_mod': V.min(), 'FE_mod': (1 - V.min() / V.max()) * 100})
    if (k + 1) % 20 == 0: print(k + 1, 'de', len(pacs))
vol, cor, pac = pd.DataFrame(vol), pd.DataFrame(cor), pd.DataFrame(pac)
s = cor.groupby(['paciente', 'instante', 'clase'])[['n_modelo', 'n_experto', 'n_comun']].sum(); s['dice'] = 2 * s.n_comun / (s.n_modelo + s.n_experto); pac['dice'] = pac.paciente.map(s.groupby('paciente').dice.mean())
vol.to_csv(f'{BASE}/volumenes_modelo_testing.csv', index=False); cor.to_csv(f'{BASE}/cortes_modelo_testing.csv', index=False); pac.to_csv(f'{BASE}/pacientes_testing.csv', index=False)
e = pac.FE_mod - pac.FE_exp
print(len(pac), 'pacientes |', len(vol), 'volumenes |', cor.groupby(['paciente', 'instante']).ngroups, 'instantes anotados')
print('Dice por estructura:', s.groupby('clase').dice.mean().round(3).to_dict(), '| media', round(s.dice.mean(), 3))
print(f'Error de FE: mediana {e.median():+.1f} pp | absoluto {e.abs().median():.1f} pp | <= 5 pp: {(e.abs() <= 5).sum()} de {len(e)}')
print('Dice medio mas bajo:\n', pac.sort_values('dice')[['paciente', 'fabricante', 'dice', 'FE_exp', 'FE_mod']].head(5).round(2).to_string(index=False))
