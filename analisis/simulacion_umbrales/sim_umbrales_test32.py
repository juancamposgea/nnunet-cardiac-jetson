"""Efecto de los umbrales de calibración INT8 en los 32 pacientes de test (primer instante, t00). Simulación en CPU con ONNX Runtime.

No ejecuta TensorRT. Cuantiza en 8 bits (y vuelve a coma flotante) los pesos por canal y las salidas de convolución, normalización y
activación, con los umbrales reales de la Xavier NX (umbral = escala x 127, de los ficheros .cache). El preprocesado, la ventana deslizante
y la reconversión son los de jetson/inferencia_jetson.py. No se cuantizan la entrada, la salida final ni las concatenaciones.

Uso: python3 sim_umbrales_test32.py MODELO.onnx REPOSITORIO CARPETA_IMAGENES CARPETA_MASCARAS_REALES SALIDA.csv
Imágenes: <paciente>.nii.gz. Máscaras: segmentaciones_<fp32|int8>__<paciente>_t00.nii.gz. No se incluyen (acuerdo de uso de M&Ms).
"""
import csv, os, re, struct, sys, time
import nibabel as nib, numpy as np, onnx, onnxruntime as ort
from onnx import helper, numpy_helper, TensorProto
MOD, REPO, IMG, REAL, SAL = sys.argv[1:6]
src = open(f'{REPO}/jetson/inferencia_jetson.py').read(); P = {}
exec('import numpy as np, nibabel as nib\nfrom scipy.ndimage import zoom, gaussian_filter\n' + src[src.index('TARGET_SPACING_INPLANE'):src.index('class MotorTensorRT')] + src[src.index('def segmentar_volumen'):src.index('def main()')], P)

def umbrales(f):
    d = {}
    for l in open(f'{REPO}/registros/xavier/{f}', encoding='latin1'):
        k, _, v = l.rstrip().rpartition(': ')
        if k and re.fullmatch('[0-9a-f]{8}', v): d[k] = 127 * struct.unpack('>f', bytes.fromhex(v))[0]
    return d
ENT, PER = umbrales('oct2026/calibracion_int8.cache'), umbrales('dic2026/calib_orig_percentil.cache')
base = onnx.load(MOD)
act = [n.output[0] for n in base.graph.node if n.op_type == 'LeakyRelu']
otras = [n.output[0] for n in base.graph.node if n.op_type in ('Conv', 'ConvTranspose', 'InstanceNormalization') and n.output[0] != base.graph.output[0].name]
assert len(act) == 26 and len(otras) == 58 and all(o in ENT and o in PER for o in act + otras)

def red(umb, ocho_bits):
    """umb: {tensor: umbral}. ocho_bits: cuantizar (8 bits) o solo recortar en el umbral."""
    m = onnx.ModelProto(); m.CopyFrom(base); g = m.graph
    if ocho_bits:
        eje = {n.input[1]: int(n.op_type == 'ConvTranspose') for n in g.node if n.op_type in ('Conv', 'ConvTranspose')}
        for t in g.initializer:
            if t.name in eje:
                w = numpy_helper.to_array(t); s = np.abs(w).max(axis=tuple(a for a in range(w.ndim) if a != eje[t.name]), keepdims=True) / 127
                t.CopyFrom(numpy_helper.from_array((np.rint(w / s) * s).astype(np.float32), t.name))
    nuevos = []
    for n in list(g.node):
        for i, x in enumerate(n.input):
            if x in umb: n.input[i] = x + '__q'
        nuevos.append(n)
        for o in n.output:
            if o not in umb: continue
            if ocho_bits:
                g.initializer.extend([helper.make_tensor(o + '__s', TensorProto.FLOAT, [], [umb[o] / 127]), helper.make_tensor(o + '__z', TensorProto.INT8, [], [0])])
                nuevos += [helper.make_node('QuantizeLinear', [o, o + '__s', o + '__z'], [o + '__i']), helper.make_node('DequantizeLinear', [o + '__i', o + '__s', o + '__z'], [o + '__q'])]
            else:
                g.initializer.extend([helper.make_tensor(o + '__a', TensorProto.FLOAT, [], [-umb[o]]), helper.make_tensor(o + '__b', TensorProto.FLOAT, [], [umb[o]])])
                nuevos.append(helper.make_node('Clip', [o, o + '__a', o + '__b'], [o + '__q']))
    del g.node[:]; g.node.extend(nuevos)
    op = ort.SessionOptions(); op.intra_op_num_threads = os.cpu_count()
    if ocho_bits: op.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL      # que no fusione los pares Q/DQ
    s = ort.InferenceSession(m.SerializeToString(), op, providers=['CPUExecutionProvider']); e = s.get_inputs()[0].name
    class Motor:
        def inferir_parche(self, p): return s.run(None, {e: p[None, None].astype(np.float32)})[0][0]
    return Motor()

mezcla = lambda a, b: {**{o: a[o] for o in otras}, **{o: b[o] for o in act}}      # a: conv. y norm.; b: activaciones
REDES = {'fp32': red({}, False), 'entropia': red(mezcla(ENT, ENT), True), 'percentil': red(mezcla(PER, PER), True),
         'entropia_act_percentil': red(mezcla(ENT, PER), True), 'percentil_act_entropia': red(mezcla(PER, ENT), True),
         'fp32_recorte_act_entropia': red({o: ENT[o] for o in act}, False)}
lee = lambda f: np.rint(np.asarray(nib.load(f).dataobj)).astype(int)
def dice(a, b):
    r = []
    for c in (1, 2, 3):
        x, y = a == c, b == c; t = x.sum() + y.sum(); r.append(2 * (x & y).sum() / t if t else np.nan)
    return np.nanmean(r)
pac = sorted(f[:6] for f in os.listdir(IMG) if f.endswith('.nii.gz')); np.random.default_rng(42).shuffle(pac); t0 = time.time()
with open(SAL, 'w', newline='') as fo:
    w = csv.writer(fo); w.writerow(['paciente', 'red', 'dice_con_fp32_sim', 'dif_volumen_VI_pct', 'dice_con_fp32_real', 'dice_con_int8_real', 'int8_real_con_fp32_real', 'int8_real_dif_volumen_VI_pct'])
    for k, p in enumerate(pac):
        d, prop = P['cargar_y_preprocesar'](f'{IMG}/{p}.nii.gz'); f32, i8 = (lee(f'{REAL}/segmentaciones_{x}__{p}_t00.nii.gz') for x in ('fp32', 'int8')); ref = None
        for n, M in REDES.items():
            s = P['reconvertir_a_espacio_original'](P['segmentar_volumen'](d, M), prop).astype(int); ref = s if ref is None else ref
            w.writerow([p, n] + [round(float(x), 5) for x in (dice(s, ref), 100 * ((s == 1).sum() / (ref == 1).sum() - 1), dice(s, f32), dice(s, i8), dice(i8, f32), 100 * ((i8 == 1).sum() / (f32 == 1).sum() - 1))])
        fo.flush(); print(k + 1, p, round(time.time() - t0), 's', flush=True)
