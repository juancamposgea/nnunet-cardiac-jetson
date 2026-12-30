"""Pasa los 235 cortes de calibración por model.onnx (FP32) y guarda, por capa, el histograma de |salida| y cuánto recorta cada
calibrador. Produce datos/activaciones.npz, que usa fig_4_7_calibradores.py. Requiere onnx, onnxruntime, nibabel y scipy.

Uso: python activaciones_calibracion.py MODELO.onnx CARPETA_CALIB_NIFTI CARPETA_REGISTROS_XAVIER SALIDA.npz
Los cortes se regeneran con el remuestreo de SciPy; no son los .npy originales, que se hicieron en Colab con nnU-Net.
"""
import sys, os, glob, re, struct, numpy as np, nibabel as nib, onnx, onnxruntime as ort
from scipy.ndimage import zoom
MODELO, NIFTI, REG, SAL = sys.argv[1:5]
def lee(f):
    d = {}
    for l in open(f):
        m = re.match(r'^(.*): ([0-9a-f]{8})\s*$', l)
        if m: d[m[1]] = struct.unpack('>f', bytes.fromhex(m[2]))[0]*127   # umbral = escala × 127
    return d
E = lee(os.path.join(REG, 'oct2026/calibracion_int8.cache')); M = lee(os.path.join(REG, 'dic2026/calib_orig_minmax.cache')); Q = lee(os.path.join(REG, 'dic2026/calib_orig_percentil.cache'))
m = onnx.load(MODELO, load_external_data=False)
ks = [k for k in M if k != 'input' and k in {o for n in m.graph.node for o in n.output}]
for k in ks:
    if k not in [o.name for o in m.graph.output]: m.graph.output.append(onnx.helper.make_empty_tensor_value_info(k))
tmp = os.path.join(os.path.dirname(os.path.abspath(MODELO)), 'model_salidas_intermedias.onnx'); onnx.save(m, tmp)
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
s = ort.InferenceSession(tmp, so, providers=['CPUExecutionProvider'])
def cortes(f):
    im = nib.load(f); d = im.get_fdata().astype(np.float32); z = [float(v) for v in im.header.get_zooms()[:3]]
    ez = int(np.argmin(d.shape)); ip = [i for i in range(3) if i != ez]
    sp = [z[i] for i in ip] if int(np.argmax(z)) == ez else [min(z)]*2      # cabecera defectuosa: como en Colab
    a = zoom(np.moveaxis(d, ez, 0), [1.0, sp[0]/1.25, sp[1]/1.25], order=3, mode='nearest'); a = ((a - a.mean())/(a.std() + 1e-8)).astype(np.float32)
    for c in a:
        h, w = c.shape; ph, pw = max(0, 320 - h), max(0, 320 - w); c = np.pad(c, ((ph//2, ph - ph//2), (pw//2, pw - pw//2)))
        t, l = (c.shape[0] - 320)//2, (c.shape[1] - 320)//2; yield c[t:t + 320, l:l + 320][None, None]
NB = 2000; tot = {k: 0 for k in ks}; sE = dict(tot); sP = dict(tot); mx = {k: 0. for k in ks}; H = {k: np.zeros(NB, np.int64) for k in ks}; imx = 0; n = 0
for f in sorted(glob.glob(os.path.join(NIFTI, '*.nii.gz'))):
    for x in cortes(f):
        imx = max(imx, float(np.abs(x).max()))
        for k, o in zip(ks, s.run(ks, {'input': x})):
            a = np.abs(o.ravel()); tot[k] += a.size; mx[k] = max(mx[k], float(a.max()))
            H[k] += np.bincount(np.minimum((a*(NB/(1.1*M[k]))).astype(np.int32), NB - 1), minlength=NB)
            sE[k] += int((a > E[k]).sum()) if k in E else 0; sP[k] += int((a > Q[k]).sum()) if k in Q else 0
        n += 1
os.remove(tmp)
np.savez_compressed(SAL, ks=np.array(ks), H=np.stack([H[k] for k in ks]), tot=[tot[k] for k in ks], sE=[sE[k] for k in ks], sP=[sP[k] for k in ks], mx=[mx[k] for k in ks],
                    E=[E.get(k, np.nan) for k in ks], P=[Q.get(k, np.nan) for k in ks], M=[M[k] for k in ks], imx=imx, n=n)
