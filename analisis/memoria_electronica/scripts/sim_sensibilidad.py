"""Sensibilidad capa a capa al recorte de entropía, para la Sección 5.7 de la memoria de Electrónica (simulación en CPU).

La red va en FP32; solo se recortan salidas de LeakyReLU en su umbral REAL de entropía (Xavier NX; el de la Orin Nano es casi igual).
  solo:   se recorta una sola de las 26 capas (dos volúmenes).
  grupos: se recortan todas menos las del grupo (codificador, decodificador o las que alimentan las convoluciones de cada variante mixta).
Mide el Dice medio de las tres estructuras con la máscara de FP32. Preprocesado y ventana deslizante de jetson/inferencia_jetson.py.
Uso: python3 sim_sensibilidad.py MODELO.onnx REPOSITORIO CARPETA_material_figuras SALIDA.csv
"""
import os, re, struct, sys
import gc
import numpy as np, onnx, onnxruntime as ort, pandas as pd
from onnx import helper as oh, numpy_helper as nh
MODELO, REPO, MAT, SAL = sys.argv[1:5]; V2 = ['C4E9I1_t00', 'D1S5T8_t23']; V5 = V2 + ['C6E0F9_t00', 'C6E0F9_t08', 'D1S5T8_t14']
src = open(os.path.join(REPO, 'jetson/inferencia_jetson.py')).read(); NS = {}
exec('import numpy as np, nibabel as nib\nfrom scipy.ndimage import zoom, gaussian_filter\n' + src[src.index('TARGET_SPACING_INPLANE'):src.index('class MotorTensorRT')] + src[src.index('def segmentar_volumen'):src.index('def main()')], NS)
m_ = (re.match(r'^(.*): ([0-9a-f]{8})\s*$', l) for l in open(os.path.join(REPO, 'registros/xavier/oct2026/calibracion_int8.cache'))); TE = {x[1]: struct.unpack('>f', bytes.fromhex(x[2]))[0] * 127 for x in m_ if x}
base = onnx.load(MODELO); LR = [o for n in base.graph.node for o in n.output if n.op_type == 'LeakyRelu']; assert len(LR) == 26 and all(o in TE for o in LR)
def motor(capas):
    m = onnx.ModelProto(); m.CopyFrom(base); g = m.graph; nodos = list(g.node); del g.node[:]; ren = {}
    for n in nodos:
        for i, x in enumerate(n.input): n.input[i] = ren.get(x, x)
        g.node.append(n)
        for o in n.output:
            if o in capas:
                for s, v in (('_lo', -TE[o]), ('_hi', TE[o])): g.initializer.append(nh.from_array(np.array(v, np.float32), o + s))
                g.node.append(oh.make_node('Clip', [o, o + '_lo', o + '_hi'], [o + '_c'])); ren[o] = o + '_c'
    so = ort.SessionOptions(); so.intra_op_num_threads = 2; s = ort.InferenceSession(m.SerializeToString(), so, providers=['CPUExecutionProvider'])
    return type('M', (), {'inferir_parche': lambda self, p: s.run(None, {'input': p[None, None].astype(np.float32)})[0][0]})()
def corre(t):
    nom, tipo, capas, vols = t; M = motor(set(capas)); r = []
    for v in vols: d, p = NS['cargar_y_preprocesar'](os.path.join(MAT, 'nifti', f'img_{v}.nii.gz')); r.append((v, NS['reconvertir_a_espacio_original'](NS['segmentar_volumen'](d, M), p)))
    print(tipo, nom[-60:], flush=True); return nom, tipo, r
corto = lambda o: re.sub(r'^/(encoder|decoder)/stages\.(\d).*convs\.(\d)/all_modules.*$', lambda x: ('E' if x[1] == 'encoder' else 'D') + x[2] + '.' + x[3], o)
E = [o for o in LR if '/encoder/' in o]; D = [o for o in LR if '/decoder/' in o]; P2 = [LR[0]]; U3 = LR[-2:]
GR = {'todas recortadas': [], 'libre el codificador': E, 'libre el decodificador': D, 'p2': P2, 'u3': U3, 'p2u3': P2 + U3}
TAR = [('FP32', 'ref', [], V5)] + [(k, 'grupos', [o for o in LR if o not in v], V5) for k, v in GR.items()] + [(corto(o), 'solo', [o], V2) for o in LR]
if __name__ == '__main__':
    dice = lambda a, b: np.mean([2 * ((a == c) & (b == c)).sum() / ((a == c).sum() + (b == c).sum()) for c in (1, 2, 3)]); filas = []; ref = None
    for t in TAR:
        n, u, r = corre(t); ref = ref or dict(r); gc.collect()
        filas += [(n, u, v, dice(s, ref[v]), 100 * ((s == 1).sum() / (ref[v] == 1).sum() - 1)) for v, s in r]
        F = pd.DataFrame(filas, columns=['nombre', 'tipo', 'volumen', 'dice_con_FP32', 'dif_volumen_VI_%']); F.round(5).to_csv(SAL, index=False)      # se guarda tras cada tarea
    for t in ('grupos', 'solo'): print(t); print(F[F.tipo == t].pivot(index='nombre', columns='volumen', values='dice_con_FP32').reindex([n for n, u, *_ in TAR if u == t]).round(3).to_string())
