"""Carga y calculos comunes del articulo de Biomedica.

Dos cohortes: T = test (32) y C = cribado (136). La anotacion del experto solo se usa para
evaluar o para analizar el error a posteriori.

No todo esta en el repositorio, porque el acuerdo de uso de M&Ms no permite redistribuirlo
(ver ../README.md):
  MMS_INFO   ruta de 211230_MnMs_Dataset_information_diagnosis_opendataset.csv, de M&Ms.
  CORTES     carpeta con cortes_modelo_sep.csv y cortes_modelo_testing.csv, que crean
             colab/04_volumenes_y_cortes_test.py y colab/03_evaluar_cribado.py.
"""
import os
import numpy as np, pandas as pd
AQUI = os.path.dirname(os.path.abspath(__file__))
D = os.path.normpath(os.path.join(AQUI, '..', 'datos')) + os.sep
CORTES = os.environ.get('CORTES', D)
MMS_INFO = os.environ.get('MMS_INFO', D + '211230_MnMs_Dataset_information_diagnosis_opendataset.csv')
def _hay(r):
    if not os.path.exists(r): raise SystemExit(f'Falta {r}. No se redistribuye: ver ../README.md')
    return r
VISTOS = ['Siemens', 'Philips']
NB, SEM = 20000, 42

def _cortes(f):
    c = pd.read_csv(_hay(os.path.join(CORTES, f)))
    c['clase'] = c.clase.replace('MYO', 'MIO')
    # z crece del apex a la base; el extremo basal es el de mayor cavidad segun el experto
    inv = {}
    for p, g in c[(c.clase == 'VI') & (c.n_experto > 0)].groupby('paciente'):
        v = g.groupby('corte').n_experto.sum(); k = max(2, len(v) // 3)
        inv[p] = v.iloc[:k].sum() > v.iloc[-k:].sum()
    c['z'] = np.where(c.paciente.map(inv), c.n_cortes - 1 - c.corte, c.corte)
    return c

def dif_ciclica(a, b, n):
    x = (a - b) % n
    return x - n if x > n / 2 else x

def _extremos(vol, tab, col='vol_VI_ml'):
    """tab: indice paciente; columnas tDe, tSe. Devuelve extremos propios y en los instantes del experto."""
    F = {}
    for p, g in vol.groupby('paciente'):
        g = g.sort_values('instante'); V = g[col].values; I = g.instante.values
        assert (I == np.arange(len(I))).all(), p
        n = len(V); td, ts = int(V.argmax()), int(V.argmin()); E, S = int(tab.tDe[p]), int(tab.tSe[p])
        F[p] = dict(n=n, td=td, ts=ts, VTD=V[td], VTS=V[ts], VTD_ie=V[E], VTS_ie=V[S], sD=dif_ciclica(td, E, n), sS=dif_ciclica(ts, S, n))
    return pd.DataFrame(F).T

def cohorte(q):
    inf = pd.read_csv(_hay(MMS_INFO)).set_index('External code')
    if q == 'T':
        c = _cortes('cortes_modelo_sep.csv'); v = pd.read_csv(D + 'volumenes_modelo_sep.csv')
    else:
        c = _cortes('cortes_modelo_testing.csv'); v = pd.read_csv(D + 'volumenes_modelo_testing.csv')
    P = sorted(c.paciente.unique()); d = pd.DataFrame(index=P)
    d['fab'] = inf.VendorName.reindex(P); d['centro'] = inf.Centre.reindex(P); d['pat'] = inf.Pathology.reindex(P)
    d['tDe'] = inf.ED.reindex(P).astype(int); d['tSe'] = inf.ES.reindex(P).astype(int); d['edad'] = inf.Age.reindex(P); d['sexo'] = inf.Sex.reindex(P)
    d['visto'] = d.fab.isin(VISTOS)
    c['fase'] = np.where(c.instante == c.paciente.map(d.tDe), 'TD', 'TS')
    c['mlm'], c['mle'] = c.n_modelo * c.ml_voxel, c.n_experto * c.ml_voxel
    e = c[c.clase == 'VI'].groupby(['paciente', 'fase']).mle.sum().unstack(); d['VTDe'], d['VTSe'] = e.TD, e.TS
    d['FEe'] = 100 * (1 - d.VTSe / d.VTDe)
    x = _extremos(v, d); d = d.join(x)
    d['FE'] = 100 * (1 - d.VTS / d.VTD); d['FE_ie'] = 100 * (1 - d.VTS_ie / d.VTD_ie)
    d['e'], d['e_ie'] = d.FE - d.FEe, d.FE_ie - d.FEe; d['efecto'] = d.FE - d.FE_ie
    s = c.groupby(['paciente', 'fase', 'clase'])[['n_modelo', 'n_experto', 'n_comun']].sum()
    dice = (2 * s.n_comun / (s.n_modelo + s.n_experto)).rename('dice').reset_index()
    u = dice.groupby(['paciente', 'clase']).dice.mean().unstack(); d = d.join(u); d['dice'] = u.mean(axis=1)
    return d, c, v, dice

def base_apex(d, c):
    """Por paciente y fase: ultimo y primer corte de VI de cada uno y volumenes con la base o el apex del experto."""
    F, X = {}, []
    vi = c[c.clase == 'VI']
    for (p, f), g in vi.groupby(['paciente', 'fase']):
        g = g.set_index('z').sort_index(); M, E = g.mlm, g.mle
        eb, ea, mb, ma = E.index[E > 0].max(), E.index[E > 0].min(), M.index[M > 0].max(), M.index[M > 0].min()
        B = M.where(M.index <= eb, 0); B = B.where(~((B.index > mb) & (B.index <= eb)), E)
        A = M.where(M.index >= ea, 0); A = A.where(~((A.index < ma) & (A.index >= ea)), E)
        F.setdefault(p, {}).update({f + '_b': B.sum(), f + '_a': A.sum(), f + '_m': M.sum(), f + '_difb': mb - eb, f + '_difa': ma - ea})
        if mb != eb: X.append(dict(p=p, fase=f, fab=d.fab[p], visto=d.visto[p], cortes=mb - eb, ml=M[M.index > eb].sum() - E[E.index > mb].sum()))
    F = pd.DataFrame(F).T.reindex(d.index)
    for k in 'ab': F['FE_' + k] = 100 * (1 - F['TS_' + k] / F['TD_' + k]); F['e_' + k] = F['FE_' + k] - d.FEe
    F['misma_base'] = (F.TD_difb == 0) & (F.TS_difb == 0)
    return F, pd.DataFrame(X)

def dice_posicion(c):
    T = []
    for (p, f, k), g in c.groupby(['paciente', 'fase', 'clase']):
        g = g.set_index('z').sort_index(); e = g.index[g.n_experto > 0]
        if len(e) == 0: continue
        a, b = e.min(), e.max(); di = lambda h: 2 * h.n_comun / (h.n_modelo + h.n_experto)
        med = g[(g.index > a) & (g.index < b) & (g.n_modelo + g.n_experto > 0)]
        T.append(dict(p=p, f=f, k=k, apex=di(g.loc[a]), medio=di(med).mean(), base=di(g.loc[b])))
    return pd.DataFrame(T)

def mm_plano():
    """Tamano de pixel de cada paciente (mm), de la celda colab_hausdorff.py."""
    return pd.read_csv(D + 'hausdorff_por_instante.csv').groupby('paciente').mm_plano.first()
UNIDAD = 'mm' if os.path.exists(D + 'hausdorff_por_instante.csv') else 'pixeles'

def bordes(d, c):
    """Desplazamiento de los bordes en mm: radio del circulo de la misma area, en pixeles, por el tamano del pixel."""
    w = c.pivot_table(index=['paciente', 'fase', 'z', 'ml_voxel'], columns='clase', values=['n_modelo', 'n_experto']).reset_index()
    q = pd.DataFrame(dict(paciente=w.paciente, fase=w.fase, ml=w.ml_voxel, vm=w['n_modelo', 'VI'], ve=w['n_experto', 'VI'], mm=w['n_modelo', 'MIO'], me=w['n_experto', 'MIO']))
    rad = lambda n: np.sqrt(n / np.pi)
    b = q[(q.vm > 0) & (q.ve > 0) & (q.mm > 0) & (q.me > 0)].copy()
    b['ri'], b['ro'] = rad(b.ve), rad(b.ve + b.me); b['int'] = rad(b.vm) - b.ri; b['ext'] = rad(b.vm + b.mm) - b.ro
    b['pared'] = b.ext - b.int; b['g'] = b.ro - b.ri
    if UNIDAD != 'mm': print('AVISO: falta hausdorff_por_instante.csv; desplazamientos en pixeles'); mm = 1.0
    else: mm = b.paciente.map(mm_plano()); assert mm.notna().all()
    for k in ('ri', 'ro', 'int', 'ext', 'pared', 'g'): b[k] = b[k] * mm
    H = b.groupby(['fase', 'paciente'])[['int', 'ext', 'pared', 'g', 'ri', 'ro']].mean()
    ml = (q.vm - q.ve) * q.ml; dos = (q.vm > 0) & (q.ve > 0); S = {}
    for f, vol in (('TD', 'VTD'), ('TS', 'VTS')):
        s = q.fase == f; bo = ml[s & dos].sum() / len(d); ex = ml[s & ~dos].sum() / len(d); tot = (d[vol] - d[vol + 'e']).mean()
        S[vol] = (bo, ex, tot - bo - ex, tot)
    t = q.groupby(['fase', 'paciente'])[['mm', 'me']].sum(); t = (t.mm / t.me - 1) * 100
    return b, H, S, t

cat = lambda f: np.where(np.asarray(f) <= 40, 0, np.where(np.asarray(f) < 50, 1, 2))
Q = lambda x: np.nanquantile(np.asarray(x, float), [.5, .25, .75])
def boot(n, seed=SEM): return np.random.default_rng(seed).integers(0, n, (NB, n))
ic = lambda v: np.percentile(v, [2.5, 97.5])
def wilson(k, n, z=1.959964):
    p = k / n; m = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * p, 100 * (m - h), 100 * (m + h)
def newcombe(k1, n1, k2, n2):
    """Diferencia de dos proporciones independientes con su IC al 95 % (Newcombe, metodo 10, basado en Wilson)."""
    p1, l1, u1 = wilson(k1, n1); p2, l2, u2 = wilson(k2, n2); d = p1 - p2
    return d, d - np.hypot(p1 - l1, u2 - p2), d + np.hypot(u1 - p1, p2 - l2)
