"""Figuras 5.4 y 5.5 de la memoria de Electrónica: calidad por precisión, por instantes y por pacientes.

Fuentes: registros/{orin,xavier/oct2026}/metricas_calidad_*.csv, registros/colab_dic2026/dice_vs_anotacion.csv (sistema 3, predictor
de referencia) y cohortes/cohorte_test_32.csv. 64 instantes anotados de los 32 pacientes de test.
Uso: python3 fig_5_4_dice.py [carpeta de salida] [carpeta del repositorio]
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
REPO = sys.argv[2] if len(sys.argv) > 2 else os.path.abspath(os.path.join(AQUI, '..', '..', '..'))
from estilo import *
import pandas as pd
plt.rcParams.update({"font.family": "Caladea", "font.size": 9})
coma = lambda v, d=2: f"{v:.{d}f}".replace('.', ',').replace('-', '−')
def lee(f):
    d = pd.read_csv(REPO + '/registros/' + f); d.index = d.paciente + '_t' + d.frame.astype(int).astype(str).str.zfill(2)
    d = d[['dice_VI', 'dice_MYO', 'dice_VD']]; d.columns = ['VI', 'MYO', 'VD']; return d.sort_index()
ref = pd.read_csv(REPO + '/registros/colab_dic2026/dice_vs_anotacion.csv'); ref = ref[ref.sistema.str.startswith('3')].pivot(index='caso', columns='clase', values='dice')[['VI', 'MYO', 'VD']].sort_index()
S = [("Referencia", ref, C_REF, TINTA), ("FP16", lee('orin/metricas_calidad_fp16.csv'), C_FP16, TINTA), ("INT8 Orin", lee('orin/metricas_calidad_int8.csv'), C_INT8, TINTA), ("INT8 Xavier", lee('xavier/oct2026/metricas_calidad_int8.csv'), '#9c4a8f', TINTA)]
assert all(s[1].index.equals(ref.index) for s in S)
r = np.random.RandomState(0)
f1 = plt.figure(figsize=(6.3, 2.85))
for j, (c, t) in enumerate((("VI", "Ventrículo izquierdo"), ("MYO", "Miocardio"), ("VD", "Ventrículo derecho"))):
    a = f1.add_axes([0.075 + j * 0.312, 0.155, 0.288, 0.735])
    for k, (n, d, col, _) in enumerate(S):
        v = d[c].values; q1, m, q3 = np.percentile(v, [25, 50, 75]); a.scatter(k - 0.17 + (r.rand(len(v)) - 0.5) * 0.36, v, s=4.5, color=col, alpha=0.6, lw=0, zorder=2)
        a.plot([k + 0.22] * 2, [q1, q3], color=TINTA, lw=3, solid_capstyle='butt', zorder=3); a.plot(k + 0.22, m, 'o', ms=4.4, mfc='white', mec=TINTA, mew=1, zorder=4); a.text(k + 0.05, 1.012, coma(m), ha='center', va='bottom', fontsize=8.6)
    a.set_ylim(0.45, 1.05); a.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); a.set_yticklabels(['0,5', '0,6', '0,7', '0,8', '0,9', '1,0'] if j == 0 else []); a.set_xlim(-0.5, 3.55); a.set_xticks(range(4))
    a.set_xticklabels(["Ref.", "FP16", "INT8\nOrin", "INT8\nXavier"], color=TINTA, fontsize=8.6); a.tick_params(axis='x', length=0); grid(a); a.set_title(t, loc='left', fontsize=9.5, fontweight='bold', pad=7)
    if j == 0: a.set_ylabel("Dice frente al experto", labelpad=3)
co = pd.read_csv(REPO + '/cohortes/cohorte_test_32.csv').set_index('paciente').fabricante
por = lambda d: d.mean(axis=1).groupby(d.index.str[:6]).mean()
p16, po, px = por(S[1][1]), por(S[2][1]), por(S[3][1]); o = (po - p16).sort_values().index
f2 = plt.figure(figsize=(6.3, 2.95)); a = f2.add_axes([0.075, 0.215, 0.915, 0.665]); X = np.arange(len(o))
for x, p in zip(X, o): a.plot([x, x], [p16[p], min(po[p], px[p])], color='#c4c4c4', lw=1.6, zorder=1, solid_capstyle='butt')
a.plot(X, p16[o], 'o', ms=5, mfc=C_FP16, mec='#8a5f00', mew=0.7, label="FP16", zorder=3); a.plot(X, po[o], '^', ms=5, mfc=C_INT8, mec='#7d3600', mew=0.7, label="INT8, Orin Nano", zorder=3); a.plot(X, px[o], 'v', ms=5, mfc='none', mec='#9c4a8f', mew=1.1, label="INT8, Xavier NX", zorder=4)
a.set_xticks(X); a.set_xticklabels([co[p][0] for p in o], color=TINTA, fontsize=8.6); a.tick_params(axis='x', length=0); a.set_xlim(-0.7, len(o) - 0.3); a.set_ylim(0.58, 0.985); a.set_yticks([0.6, 0.7, 0.8, 0.9]); a.set_yticklabels(['0,6', '0,7', '0,8', '0,9']); grid(a)
a.set_ylabel("Dice medio del paciente", labelpad=3); a.set_xlabel("32 pacientes, de mayor a menor pérdida en la Orin Nano  (C, Canon; G, GE; P, Philips; S, Siemens)", labelpad=4)
f2.legend(*a.get_legend_handles_labels(), loc='center', bbox_to_anchor=(0.53, 0.945), ncol=3, handletextpad=0.2, columnspacing=2.2, borderpad=0)
print('orden', list(o[:4]), 'más de 0,05:', ((po - p16) < -.05).sum(), ((px - p16) < -.05).sum())
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    for f, n in ((f1, 'fig_5_4_dice'), (f2, 'fig_5_5_pacientes')): f.savefig(os.path.join(dest, n + '.png'), dpi=300); f.savefig(os.path.join(dest, n + '.pdf'))
