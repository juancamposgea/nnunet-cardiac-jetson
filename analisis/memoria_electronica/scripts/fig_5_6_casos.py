"""Figura 5.6 de la memoria de Electrónica: tres casos vistos en FP16 y en INT8 con entropía (Xavier NX).

La figura contiene imágenes de M&Ms (C6E0F9, C4E9I1 y D1S5T8), que no se incluyen: no publicarla sin el permiso por escrito de sus autores.
Imágenes y anotación: carpeta nifti del material; máscaras: carpeta mascaras_xavier. Ver LEEME.md.
Corte mostrado: el que tiene más vóxeles distintos entre FP16 e INT8 en cada caso.
Uso: python3 fig_5_6_casos.py [carpeta de salida] [carpeta material_figuras]
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
MAT = sys.argv[2] if len(sys.argv) > 2 else os.environ.get('MATERIAL_MMS', '')
if not os.path.isdir(os.path.join(MAT, 'nifti')): sys.exit('Faltan las imágenes de M&Ms, que no se incluyen: ver analisis/memoria_electronica/LEEME.md')
from estilo import *
import nibabel as nib
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
plt.rcParams.update({"font.family": "Caladea", "font.size": 9})
CASOS = [("C6E0F9_t00", "Caso habitual\n(C6E0F9)", ("0,94", "0,90")), ("C4E9I1_t00", "Pérdida de\nla base\n(C4E9I1)", ("0,85", "0,69")), ("D1S5T8_t23", "Peor caso\n(D1S5T8)", ("0,86", "0,53"))]
COL = {1: '#F0A30A', 2: '#4FB3E8', 3: '#E07BB5'}
abre = lambda p: np.asarray(nib.load(p).dataobj)
fig = plt.figure(figsize=(6.3, 4.72)); L, T, w, h = 0.138, 0.925, 0.211, 0.211 * 6.3 / 4.72
for f, (caso, rot, dic) in enumerate(CASOS):
    img = abre(f'{MAT}/nifti/img_{caso}.nii.gz').astype(float); ex = np.rint(abre(f'{MAT}/nifti/lab_{caso}.nii.gz')).astype(int)
    m = {p: np.rint(abre(f'{MAT}/mascaras_xavier/segmentaciones_{p}/{caso}.nii.gz')).astype(int) for p in ('fp16', 'int8')}
    ez = int(np.argmin(img.shape)); mv = lambda a: np.moveaxis(a, ez, 0); img, ex = mv(img), mv(ex); m = {k: mv(v) for k, v in m.items()}; assert img.shape == ex.shape == m['fp16'].shape
    z = int(np.argmax([(m['fp16'][k] != m['int8'][k]).sum() for k in range(len(img))])); I, E = img[z].T, ex[z].T; todo = E + m['fp16'][z].T
    yy, xx = np.nonzero(todo); cy, cx = (yy.min() + yy.max()) / 2, (xx.min() + xx.max()) / 2; r = max(np.ptp(yy), np.ptp(xx)) * 0.72
    lo, hi = np.percentile(I[max(0, int(cy - r)):int(cy + r), max(0, int(cx - r)):int(cx + r)], [1, 99.5]); print(caso, img.shape, 'corte', z, 'distintos', (m['fp16'][z] != m['int8'][z]).sum(), 'cortes con anotacion', [k for k in range(len(ex)) if ex[k].any()])
    for c, (tit, M_) in enumerate((("Imagen", None), ("Experto", E), ("FP16", m['fp16'][z].T), ("INT8, entropía", m['int8'][z].T))):
        a = fig.add_axes([L + c * (w + 0.0055), T - (f + 1) * h - f * 0.0075, w, h]); a.imshow(I, cmap='gray', vmin=lo, vmax=hi, interpolation='bilinear')
        if M_ is not None:
            for k, col in COL.items():
                if not (M_ == k).any(): continue
                rgba = np.zeros(M_.shape + (4,)); rgba[M_ == k] = to_rgb(col) + (0.33,); a.imshow(rgba, interpolation='nearest'); a.contour(M_ == k, levels=[0.5], colors=[col], linewidths=1.1)
        a.set_xlim(cx - r, cx + r); a.set_ylim(cy + r, cy - r); a.axis('off')
        if f == 0: fig.text(L + c * (w + 0.0055) + w / 2, 0.948, tit, ha='center', va='center', fontweight='bold')
        if c > 1: a.text(0.96, 0.04, dic[c - 2], transform=a.transAxes, ha='right', va='bottom', color='white', fontsize=9.5, fontweight='bold')
    fig.text(0.004, T - (f + 0.5) * h - f * 0.0075, rot.replace('\n', '\n'), va='center', ha='left', fontsize=8.6)
fig.legend([Patch(fc=to_rgb(c) + (0.45,), ec=c) for c in COL.values()], ["Cavidad del VI", "Miocardio", "Cavidad del VD"], loc='lower center', bbox_to_anchor=(0.56, -0.004), ncol=3, columnspacing=2, handlelength=1.2, borderpad=0)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    fig.savefig(os.path.join(dest, 'fig_5_6_casos.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_5_6_casos.pdf'))
