"""Figura 5.11 de la memoria de Electrónica: qué pasa al intercambiar solo los umbrales de LeakyReLU (simulación).

La figura contiene imágenes de M&Ms (D1S5T8), que no se incluyen: no publicarla sin el permiso por escrito de sus autores.
(a) sim_umbrales_test32.csv: 32 pacientes de test, primer instante (analisis/simulacion_umbrales). (b) sim_calibradores.npz, que contiene máscaras y no se incluye (lo genera
sim_calibradores.py), e imágenes del material.
Uso: python3 fig_5_11_intercambio.py [carpeta de salida] [carpeta de sim_calibradores.npz] [carpeta material_figuras]
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
DAT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(AQUI), 'datos'); MAT = sys.argv[3] if len(sys.argv) > 3 else os.environ.get('MATERIAL_MMS', '')
if not os.path.isdir(os.path.join(MAT, 'nifti')): sys.exit('Faltan las imágenes de M&Ms, que no se incluyen: ver analisis/memoria_electronica/LEEME.md')
from estilo import *
import nibabel as nib, pandas as pd
plt.rcParams.update({"font.family": "Caladea", "font.size": 9}); CE, CP = '#9c4a8f', '#0072B2'
S = pd.read_csv(os.path.join(os.path.abspath(os.path.join(AQUI, '..', '..', '..')), 'analisis', 'simulacion_umbrales', 'sim_umbrales_test32.csv')).pivot(index='paciente', columns='red', values='dice_con_fp32_sim'); Z = np.load(os.path.join(DAT, 'sim_calibradores.npz')); assert len(S) == 32
CR = '#5A6B7B'; COL = [('entropia', "entropía", "entropía", CE), ('percentil_act_entropia', "entropía", "percentil", CE), ('fp32_recorte_act_entropia', "entropía", "FP32", CR), ('entropia_act_percentil', "percentil", "entropía", CP), ('percentil', "percentil", "percentil", CP)]
fig = plt.figure(figsize=(6.3, 3.0)); fig.text(0.005, 0.955, "(a) Coincidencia con FP32", fontweight='bold', va='center'); fig.text(0.565, 0.955, "(b) D1S5T8 en telediástole", fontweight='bold', va='center')
a = fig.add_axes([0.082, 0.285, 0.44, 0.59]); a.axvspan(2.5, 4.6, color='#eef4fa', lw=0, zorder=0); a.axvspan(-0.6, 2.5, color='#f6eef5', lw=0, zorder=0); r = np.random.RandomState(4)
for k, (n, _, _, c) in enumerate(COL):
    y = S[n].values; q1, m, q3 = np.percentile(y, [25, 50, 75]); a.scatter(k - 0.14 + (r.rand(len(y)) - 0.5) * 0.26, y, s=10, color=c, alpha=0.65, lw=0, zorder=3)
    a.plot([k + 0.2] * 2, [q1, q3], color=TINTA, lw=3.2, solid_capstyle='butt', zorder=3); a.plot(k + 0.2, m, 'o', ms=4.6, mfc='white', mec=TINTA, mew=1, zorder=4); a.text(k, 1.012, f"{m:.3f}".replace('.', ','), ha='center', va='bottom', fontsize=8.8)
a.set_xlim(-0.6, 4.6); a.set_ylim(0.66, 1.05); a.set_yticks([0.7, 0.8, 0.9, 1]); a.set_yticklabels(['0,7', '0,8', '0,9', '1']); grid(a); a.set_ylabel("Dice medio con FP32", labelpad=2); a.set_xticks(range(5)); a.set_xticklabels([n[1] + '\n' + n[2] for n in COL], fontsize=8.4, color=TINTA, linespacing=1.35); a.tick_params(axis='x', length=0)
fig.text(0.302, 0.075, "Arriba, umbrales de LeakyReLU; abajo, las demás capas", ha='center', va='center', fontsize=8.4, color='#555555')
v = 'D1S5T8_t23'; I = np.moveaxis(np.asarray(nib.load(f'{MAT}/nifti/img_{v}.nii.gz').dataobj).astype(float), 2, 0); q = lambda n: np.moveaxis(Z[f'{n}|{v}'], 2, 0); F = q('FP32'); z = 5; im = I[z].T; yy, xx = np.nonzero(F[z].T); cy, cx, r = (yy.min() + yy.max()) / 2, (xx.min() + xx.max()) / 2, max(np.ptp(yy), np.ptp(xx)) * 0.62
vis = im[int(cy - r):int(cy + r), int(cx - r):int(cx + r)]; CL = {1: '#FF5A1F', 2: '#FFD400', 3: '#35C3F3'}; w = 0.205
for k, (n, t) in enumerate((('FP32', "FP32"), ('Entropía', "Todos de entropía"), ('Percentil, LeakyReLU de entropía', "LeakyReLU de entropía"), ('Entropía, LeakyReLU de percentil', "LeakyReLU de percentil"))):
    ax = fig.add_axes([0.565 + (k % 2) * 0.22, 0.525 - (k // 2) * 0.425, w, w * 6.3 / 3.0 * 0.80]); ax.imshow(im, cmap='gray', vmin=np.percentile(vis, 1), vmax=np.percentile(vis, 99.5), interpolation='bilinear'); M = q(n)[z].T
    for c, h in CL.items():
        if (M == c).any(): ax.contour(M == c, levels=[0.5], colors=[h], linewidths=1.3)
    ax.set_xlim(cx - r, cx + r); ax.set_ylim(cy + r * 0.80, cy - r * 0.80); ax.axis('off'); ax.set_title(t, fontsize=8.6, pad=2)
h = [plt.Line2D([], [], color=c, lw=2) for c in CL.values()]; fig.legend(h, ["VI", "Miocardio", "VD"], loc='center', bbox_to_anchor=(0.777, 0.045), ncol=3, columnspacing=1.4, handlelength=1.4, handletextpad=0.4, borderpad=0)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    fig.savefig(os.path.join(dest, 'fig_5_11_intercambio.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_5_11_intercambio.pdf'))
