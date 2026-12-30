"""Recorte de entropía solo a la entrada de las convoluciones que cada variante mixta ejecuta en INT8 (Sección 5.7, simulación en CPU).

El reparto real de cada motor de la Orin Nano sale de reparto_capas_mixto.csv (carpeta datos).
La red va en FP32; si una convolución va en INT8, la salida de LeakyReLU que lee (directamente o por una concatenación) se recorta en su
umbral de entropía; si va en FP16, la lee entera. Se compara con el Dice frente al experto que dio el motor real.
Uso: python3 sim_variantes.py MODELO.onnx REPOSITORIO CARPETA_material_figuras reparto_capas_mixto.csv SALIDA.csv
"""
import csv, os, re, sys
import nibabel as nib
REP, SAL2 = sys.argv[4], sys.argv[5]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_sensibilidad import *      # base, TE, LR, NS, V5 (usa los tres primeros argumentos)
CONV = [n for n in base.graph.node if n.op_type in ('Conv', 'ConvTranspose')]
R = [r for r in csv.DictReader(open(REP)) if re.search('Conv|Deconv', r['tipo'])]; PREC = {e: {r['capa'].split(' + ')[0].strip(): r['clase'] for r in R if r['engine'] == e} for e in ('model_int8', 'model_int8_mixto_u3', 'model_int8_mixto_libre')}
assert all(sum(n.name in p for n in CONV) == 33 for p in PREC.values()), [[n.name for n in CONV if n.name not in p] for p in PREC.values()]
def motor2(int8):
    m = onnx.ModelProto(); m.CopyFrom(base); g = m.graph; nodos = list(g.node); del g.node[:]; cat = {n.output[0]: n for n in nodos if n.op_type == 'Concat'}; hay = set(); lee_int8 = set(); usa = {}
    for n in nodos:
        if n.op_type in ('Conv', 'ConvTranspose') and n.name in int8:
            if n.input[0] in cat: lee_int8.add(cat[n.input[0]].name)
            lee_int8.add(n.name)
    for n in nodos:
        if n.name in lee_int8:
            for i, x in enumerate(n.input):
                if x in TE and x in LR:
                    if x not in hay:
                        for s, v in (('_lo', -TE[x]), ('_hi', TE[x])): g.initializer.append(nh.from_array(np.array(v, np.float32), x + s))
                        g.node.append(oh.make_node('Clip', [x, x + '_lo', x + '_hi'], [x + '_c'])); hay.add(x)
                    n.input[i] = x + '_c'
        g.node.append(n)
    so = ort.SessionOptions(); so.intra_op_num_threads = 2; s = ort.InferenceSession(m.SerializeToString(), so, providers=['CPUExecutionProvider']); return type('M', (), {'inferir_parche': lambda self, p: s.run(None, {'input': p[None, None].astype(np.float32)})[0][0]})(), len(hay)
def corre2(t):
    e, int8 = t; M, k = motor2(int8); r = []
    for v in V5:
        d, p = NS['cargar_y_preprocesar'](os.path.join(MAT, 'nifti', f'img_{v}.nii.gz')); s = NS['reconvertir_a_espacio_original'](NS['segmentar_volumen'](d, M), p); L = np.rint(np.asarray(nib.load(os.path.join(MAT, 'nifti', f'lab_{v}.nii.gz')).dataobj)).astype(int)
        r.append((e, k, v, np.mean([2 * ((s == c) & (L == c)).sum() / ((s == c).sum() + (L == c).sum()) for c in (1, 2, 3)]), 100 * ((s == 1).sum() / (L == 1).sum() - 1)))
    return r
if __name__ == '__main__':
    FORZ = {'p2, solo lo forzado': {CONV[0].name, CONV[1].name}, 'u3, solo lo forzado': {n.name for n in CONV[-3:]}}; T = [('FP32', set())] + [(e, {k for k, c in p.items() if c == 'INT8'}) for e, p in PREC.items()] + [(e, {n.name for n in CONV} - f) for e, f in FORZ.items()]
    F = pd.DataFrame([x for t in T for x in corre2(t)], columns=['motor', 'LeakyReLU_recortadas', 'volumen', 'dice_experto', 'dif_volumen_VI_%'])
    q = pd.read_csv(os.path.join(REPO, 'analisis/figuras/datos/cribado_mixto_detalle.csv')); q.columns = [c.strip() for c in q.columns]; q['motor'] = q.engine.str.strip().str.replace('.engine', ''); q['volumen'] = q.case; q['dice_real'] = q[['dice_VI', 'dice_MYO', 'dice_VD']].mean(axis=1); q['vol_real_%'] = 100 * (q.vol_ia / q.vol_med - 1)
    q.loc[q.motor == 'model_fp16', 'motor'] = 'FP32'; F = F.merge(q[['motor', 'volumen', 'dice_real', 'vol_real_%']], how='left', on=['motor', 'volumen']); F.round(5).to_csv(SAL2, index=False); print(F.round(3).to_string())
