"""Figura 4.9 de la memoria de Electrónica: ventana deslizante sobre tres cortes reales y pesos gaussianos (inferencia_jetson.py).

La figura contiene imágenes de M&Ms (C6E0F9, D1S5T8 y E1L8Y4), que no se incluyen: no publicarla sin el permiso por escrito de sus autores.
Cada corte, el central del volumen, se remuestrea a 1,25 mm como en el despliegue.
Uso: python3 fig_4_9_ventana.py [carpeta de salida] [carpetas con las imágenes img_*.nii.gz, separadas por ;]
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
from estilo import *
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter
plt.rcParams.update({"font.family": "Caladea", "font.size": 9})
def pasos(n, t=320, s=0.5):
    if n <= t: return [0]
    k = int(np.ceil((n - t)/(t*s))) + 1; return [int(round((n - t)/(k - 1)*i)) for i in range(k)]
CV = ['#56B4E9', '#F28E2B', '#3ddc97', '#ff7ac6']; LS = ['-', (0, (5, 2)), (0, (1.2, 1.2)), (0, (5, 1.5, 1.2, 1.5))]
W, HF = 6.3, 2.0; esc = 1.33/352; fig = plt.figure(figsize=(W, HF))
import nibabel as nib
from scipy.ndimage import zoom
IMG = sys.argv[2].split(';') if len(sys.argv) > 2 else [os.path.join(os.environ.get('MATERIAL_MMS', ''), 'nifti')]
if not any(os.path.isdir(d) for d in IMG): sys.exit('Faltan las imágenes de M&Ms, que no se incluyen: ver analisis/memoria_electronica/LEEME.md')
fig.text(0.004, 0.945, "(a) Parches necesarios según el tamaño del corte", fontweight='bold', va='center')
for x0, caso in zip((0.05, 1.5, 2.95), ("C6E0F9_t00", "D1S5T8_t14", "E1L8Y4_t24")):
    ruta = [r for r in (f'{d}/img_{caso}.nii.gz' for d in IMG) if os.path.exists(r)][0]; n_ = nib.load(ruta); v = np.asarray(n_.dataobj).astype(float); ez = int(np.argmin(v.shape)); esp = [float(q) for i, q in enumerate(n_.header.get_zooms()[:3]) if i != ez]
    c = np.moveaxis(v, ez, 0)[v.shape[ez] // 2]; c = zoom(c, [e / 1.25 for e in esp], order=3, mode='nearest').T; h, w = c.shape; print(caso, v.shape, 'espaciado', esp, 'remuestreado', c.shape)
    ax = fig.add_axes([x0/W, 0.08/HF, 352*esc/W, 352*esc/HF]); H, A = max(h, 320), max(w, 320)
    ax.imshow(c, cmap='gray', vmin=np.percentile(c, 1), vmax=np.percentile(c, 99.3), extent=(-w/2, w/2, h/2, -h/2), interpolation='bilinear'); ax.set_xlim(-176, 176); ax.set_ylim(176, -176); ax.axis('off'); n = 0
    for sy in pasos(H):
        for sx in pasos(A):
            ax.add_patch(Rectangle((-A/2 + sx, -H/2 + sy), 320, 320, fc='none', ec=CV[n], lw=1.5, ls=LS[n])); n += 1
    fig.text((x0 + 176*esc)/W, 1.56/HF, f"{h} × {w}: " + ("1 parche" if n == 1 else f"{n} parches"), ha='center', va='center', fontsize=8.8)
g = np.zeros((320, 320), np.float32); g[160, 160] = 1; g = gaussian_filter(g, 40, mode='constant'); g = np.clip(g/g.max(), 1e-4, None)
fig.text(4.52/W, 0.945, "(b) Peso de cada píxel", fontweight='bold', va='center')
ax = fig.add_axes([4.68/W, 0.24/HF, 1.17/W, 1.17/HF]); cm = LinearSegmentedColormap.from_list('a', ['#ffffff', '#9ecae1', '#0072B2', '#08306b'])
im = ax.imshow(g, cmap=cm, vmin=0, vmax=1, extent=(0, 320, 320, 0)); ax.set_xticks([0, 160, 320]); ax.set_yticks([0, 160, 320])
for s in ax.spines.values(): s.set_visible(True)
cb = fig.colorbar(im, cax=fig.add_axes([5.94/W, 0.24/HF, 0.08/W, 1.17/HF]), ticks=[0, 0.5, 1]); cb.ax.set_yticklabels(['0', '0,5', '1']); cb.outline.set_linewidth(0.6); cb.ax.tick_params(length=2)
ax.text(160, -28, "Parche de 320 × 320", ha='center', va='center', fontsize=8.8)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    fig.savefig(os.path.join(dest, 'fig_4_9_ventana.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_4_9_ventana.pdf'))
