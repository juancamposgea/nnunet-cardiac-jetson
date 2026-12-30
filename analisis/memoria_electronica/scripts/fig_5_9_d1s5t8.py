"""Figura 5.9 de la memoria de Electrónica: D1S5T8, el caso extremo de INT8 con entropía (Xavier NX).

La figura contiene imágenes de M&Ms (D1S5T8), que no se incluyen: no publicarla sin el permiso por escrito de sus autores.
Imágenes, anotación y máscaras: carpeta del material (ver LEEME.md).
Uso: python3 fig_5_9_d1s5t8.py [carpeta de salida] [carpeta material_figuras]
"""
import os, sys, glob
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
MAT = sys.argv[2] if len(sys.argv) > 2 else os.environ.get('MATERIAL_MMS', '')
if not os.path.isdir(os.path.join(MAT, 'nifti')): sys.exit('Faltan las imágenes de M&Ms, que no se incluyen: ver analisis/memoria_electronica/LEEME.md')
from estilo import *
import nibabel as nib
plt.rcParams.update({"font.family": "Caladea", "font.size": 9})
P, C16, C8 = 'D1S5T8', '#D98E00', '#D14A00'; lee = lambda p: (np.rint(np.asarray(nib.load(p).dataobj)), float(np.prod(nib.load(p).header.get_zooms()[:3])) / 1000)
V = {}
for p in ('fp16', 'int8'):
    V[p] = [(lambda m, v: (m == 1).sum() * v)(*lee(f)) for f in sorted(glob.glob(f'{MAT}/mascaras_xavier/segmentaciones_{p}/{P}_t*.nii.gz'))]
E = {t: (lambda m, v: (m == 1).sum() * v)(*lee(f'{MAT}/nifti/lab_{P}_t{t}.nii.gz')) for t in (23, 14)}
for p, v in V.items(): v = np.array(v); print(p, len(v), 'max', v.max().round(1), v.argmax(), 'min', v.min().round(1), v.argmin(), 'FE', round(100 * (1 - v.min() / v.max()), 1), 't23', round(v[23], 1), 't14', round(v[14], 1), 'FE experto-inst', round(100 * (1 - v[14] / v[23]), 1))
print('experto', E, round(100 * (1 - E[14] / E[23]), 1))
fig = plt.figure(figsize=(6.3, 2.7)); fig.text(0.005, 0.95, "(a) Volumen del VI en el ciclo", fontweight='bold', va='center'); fig.text(0.50, 0.95, "(b) Contorno del VI en los instantes del experto", fontweight='bold', va='center')
a = fig.add_axes([0.075, 0.185, 0.385, 0.66]); t = np.arange(len(V['fp16']))
for p, c, n, ls in (('fp16', C16, 'FP16', '-'), ('int8', C8, 'INT8', (0, (4, 1.5)))):
    v = np.array(V[p]); a.plot(t, v, color=c, lw=1.6, ls=ls, label=n, zorder=2); 
    for i in (v.argmax(), v.argmin()): a.plot(i, v[i], 'o', ms=5.5, mfc='white', mec=c, mew=1.5, zorder=4)
a.plot(list(E), list(E.values()), 'D', ms=5.5, color=TINTA, label='Experto', zorder=5); a.set_ylim(0, 175); a.set_xlim(-1, len(t)); a.set_xticks([0, 5, 10, 15, 20, 25]); a.set_xlabel("Instante del ciclo", labelpad=2); a.set_ylabel("Volumen (mL)", labelpad=3); grid(a); a.legend(loc='lower left', ncol=3, columnspacing=1.0, handlelength=1.7, handletextpad=0.4, fontsize=8.6, borderpad=0, bbox_to_anchor=(0.0, 0.0))
for k, (tt, tit) in enumerate(((23, "Telediástole"), (14, "Telesístole"))):
    I = np.moveaxis(np.asarray(nib.load(f'{MAT}/nifti/img_{P}_t{tt}.nii.gz').dataobj).astype(float), 2, 0); M = {'exp': lee(f'{MAT}/nifti/lab_{P}_t{tt}.nii.gz')[0]}; M.update({p: lee(f'{MAT}/mascaras_xavier/segmentaciones_{p}/{P}_t{tt}.nii.gz')[0] for p in ('fp16', 'int8')}); M = {q: np.moveaxis(m, 2, 0) for q, m in M.items()}; z = 5; im = I[z].T
    if k == 0: yy, xx = np.nonzero(M['exp'][z].T); cy, cx, r = (yy.min() + yy.max()) / 2, (xx.min() + xx.max()) / 2, max(np.ptp(yy), np.ptp(xx)) * 0.62
    ax = fig.add_axes([0.50 + k * 0.25, 0.185, 0.243, 0.243 * 6.3 / 2.7]); s = im[int(cy - r):int(cy + r), int(cx - r):int(cx + r)]; ax.imshow(im, cmap='gray', vmin=np.percentile(s, 1), vmax=np.percentile(s, 99.5), interpolation='bilinear')
    for q, c, lw, ls in (('exp', 'white', 2.0, '-'), ('fp16', '#FFB000', 1.4, '-'), ('int8', '#FF5A1F', 1.6, (0, (3, 1.2)))): ax.contour(M[q][z].T == 1, levels=[0.5], colors=[c], linewidths=lw, linestyles=[ls])
    ax.set_xlim(cx - r, cx + r); ax.set_ylim(cy + r, cy - r); ax.axis('off'); ax.set_title(tit, fontsize=9, pad=3)
h = [plt.Line2D([], [], color=c, lw=2, ls=l) for c, l in (('#9a9a9a', '-'), ('#FFB000', '-'), ('#FF5A1F', (0, (3, 1.2))))]; fig.legend(h, ["Experto (blanco)", "FP16", "INT8"], loc='center', bbox_to_anchor=(0.745, 0.10), ncol=3, columnspacing=1.6, handlelength=1.8, borderpad=0)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    fig.savefig(os.path.join(dest, 'fig_5_9_d1s5t8.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_5_9_d1s5t8.pdf'))
