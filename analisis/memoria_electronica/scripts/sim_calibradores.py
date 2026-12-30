"""Simulación en FP32 del efecto de los umbrales de cada calibrador INT8, para la Sección 5.6 de la memoria de Electrónica.

Toma model.onnx y añade a cada salida de convolución, normalización y LeakyReLU el recorte y el redondeo de INT8 con los umbrales
REALES de la Xavier NX (ficheros .cache; umbral = escala × 127). Los pesos se cuantizan por canal. No ejecuta TensorRT: es una
simulación en CPU con ONNX Runtime. El preprocesado, la ventana deslizante y la vuelta al espacio original son los de
jetson/inferencia_jetson.py. No se cuantizan la entrada, la salida final ni las concatenaciones (el percentil no guarda umbral propio).

Uso: python3 sim_calibradores.py MODELO.onnx REPOSITORIO CARPETA_material_figuras CARPETA_SALIDA
Volúmenes: los cinco de test con imagen y anotación en material_figuras (tres pacientes). Unos cinco minutos con dos núcleos.
"""
import os, re, struct, sys, time
import nibabel as nib, numpy as np, onnx, onnxruntime as ort, pandas as pd
from onnx import helper as oh, numpy_helper as nh
MODELO, REPO, MAT, SAL = sys.argv[1:5]
VOL = ['C4E9I1_t00', 'C6E0F9_t00', 'C6E0F9_t08', 'D1S5T8_t14', 'D1S5T8_t23']
src = open(os.path.join(REPO, 'jetson/inferencia_jetson.py')).read()          # solo las partes que no usan TensorRT ni PyTorch
NS = {}; exec('import numpy as np, nibabel as nib\nfrom scipy.ndimage import zoom, gaussian_filter\n' + src[src.index('TARGET_SPACING_INPLANE'):src.index('class MotorTensorRT')] + src[src.index('def segmentar_volumen'):src.index('def main()')], NS)
def lee(f):
    m = (re.match(r'^(.*): ([0-9a-f]{8})\s*$', l) for l in open(os.path.join(REPO, 'registros/xavier', f))); return {x[1]: struct.unpack('>f', bytes.fromhex(x[2]))[0] * 127 for x in m if x}
TE, TP, TM = lee('oct2026/calibracion_int8.cache'), lee('dic2026/calib_orig_percentil.cache'), lee('dic2026/calib_orig_minmax.cache')
base = onnx.load(MODELO); T_ = [o for n in base.graph.node for o in n.output if o in TE and o != 'output' and 'Concat' not in o]; LR = [o for o in T_ if 'LeakyRelu' in o]; assert (len(T_), len(LR)) == (84, 26) and all(o in TP for o in T_)
def motor(T, pesos=True, redondeo=True):
    m = onnx.ModelProto(); m.CopyFrom(base); g = m.graph; ini = lambda v, n: g.initializer.append(nh.from_array(np.array(v[0], v[1]), n))
    if pesos:
        w = {n.input[1]: (1 if n.op_type == 'ConvTranspose' else 0) for n in g.node if n.op_type in ('Conv', 'ConvTranspose')}
        for t in g.initializer:
            if t.name in w: a = nh.to_array(t); s = np.abs(a).max(axis=tuple(i for i in range(4) if i != w[t.name]), keepdims=True) / 127; t.CopyFrom(nh.from_array((np.clip(np.round(a / s), -127, 127) * s).astype(np.float32), t.name))
    if T:
        nodos = list(g.node); del g.node[:]; ren = {}
        for n in nodos:
            for i, x in enumerate(n.input): n.input[i] = ren.get(x, x)
            g.node.append(n)
            for o in n.output:
                if o in T:
                    ini((-T[o], np.float32), o + '_lo'); ini((T[o], np.float32), o + '_hi'); g.node.append(oh.make_node('Clip', [o, o + '_lo', o + '_hi'], [o + '_c'])); ren[o] = o + '_c'
                    if redondeo:
                        ini((T[o] / 127, np.float32), o + '_s'); ini((0, np.int8), o + '_z'); g.node.append(oh.make_node('QuantizeLinear', [o + '_c', o + '_s', o + '_z'], [o + '_i'])); g.node.append(oh.make_node('DequantizeLinear', [o + '_i', o + '_s', o + '_z'], [o + '_q'])); ren[o] = o + '_q'
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL if T else ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s = ort.InferenceSession(m.SerializeToString(), so, providers=['CPUExecutionProvider']); return type('M', (), {'inferir_parche': lambda self, p: s.run(None, {'input': p[None, None].astype(np.float32)})[0][0]})()
mz = lambda A, B: {o: (B if o in LR else A)[o] for o in T_}
VAR = {'FP32': (None, False), 'Entropía': (mz(TE, TE),), 'Percentil': (mz(TP, TP),), 'MinMax': (mz(TM, TM),), 'Entropía, LeakyReLU de percentil': (mz(TE, TP),), 'Percentil, LeakyReLU de entropía': (mz(TP, TE),),
       'FP32 con recorte de entropía en LeakyReLU': ({o: TE[o] for o in LR}, False, False)}
im = lambda *p: np.rint(np.asarray(nib.load(os.path.join(MAT, *p)).dataobj)).astype(int); dice = lambda a, b: [2 * ((a == c) & (b == c)).sum() / ((a == c).sum() + (b == c).sum()) for c in (1, 2, 3)]
PRE = {v: NS['cargar_y_preprocesar'](os.path.join(MAT, 'nifti', f'img_{v}.nii.gz')) for v in VOL}; SEG = {}; t0 = time.time()
for n, a in VAR.items():
    M = motor(*a)
    for v in VOL: SEG[n, v] = NS['reconvertir_a_espacio_original'](NS['segmentar_volumen'](PRE[v][0], M), PRE[v][1])
    print(n, round(time.time() - t0), 's', flush=True)
for v in VOL: SEG['INT8 real (entropía)', v] = im('mascaras_xavier/segmentaciones_int8', f'{v}.nii.gz')
filas = []
for (n, v), s in SEG.items():
    L, d = im('nifti', f'lab_{v}.nii.gz'), 0; d = dice(s, L); filas.append((n, v, *d, np.mean(d), 100 * ((s == 1).sum() / (L == 1).sum() - 1), np.mean(dice(s, SEG['FP32', v])), np.mean(dice(s, SEG['INT8 real (entropía)', v]))))
S = pd.DataFrame(filas, columns=['simulacion', 'volumen', 'dice_VI', 'dice_MIO', 'dice_VD', 'dice_medio', 'dif_volumen_VI_%', 'dice_con_FP32', 'dice_con_INT8_real']); S.round(5).to_csv(os.path.join(SAL, 'sim_calibradores.csv'), index=False)
np.savez_compressed(os.path.join(SAL, 'sim_calibradores.npz'), **{f'{a}|{b}': s.astype(np.uint8) for (a, b), s in SEG.items()}); print(S.pivot(index='simulacion', columns='volumen', values='dice_medio').round(3).to_string()); print(S.pivot(index='simulacion', columns='volumen', values='dif_volumen_VI_%').round(1).to_string()); print(S.pivot(index='simulacion', columns='volumen', values='dice_con_FP32').round(3).to_string())
