"""Figura 6.2 de la memoria de Electrónica: (a) pérdida de Dice y cambio de la FE de cada paciente al pasar de FP16 a INT8 con entropía (Orin Nano);
(b) error absoluto medio de la FE frente a la diferencia entre expertos de Bai et al. (2018, Tabla 9: 3,0 a 3,8 pp).
Uso: python3 fig_6_2_dice_fe.py [carpeta de salida] [carpeta del repositorio]
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
REPO = sys.argv[2] if len(sys.argv) > 2 else os.path.abspath(os.path.join(AQUI, '..', '..', '..'))
from estilo import *
import pandas as pd
plt.rcParams.update({"font.family": "Caladea", "font.size": 9}); co = lambda v, d=1: f"{v:.{d}f}".replace('.', ',').replace('-', '−'); R = REPO + '/registros/'
def dice(f): d = pd.read_csv(R + f).dropna(subset=['dice_VI']); return d.assign(m=d[['dice_VI', 'dice_MYO', 'dice_VD']].mean(axis=1)).groupby('paciente').m.mean()
def fe(f): return pd.read_csv(R + f).set_index('paciente')
A, B = fe('orin/fraccion_eyeccion_fp16.csv'), fe('orin/fraccion_eyeccion_int8.csv'); T = pd.DataFrame(dict(dice=dice('orin/metricas_calidad_int8.csv') - dice('orin/metricas_calidad_fp16.csv'), fe=B['FE_IA_%'] - A['FE_IA_%']))
MAE = [('Referencia', 4.16, '#8A8A8A')] + [(n, (fe(f)['FE_IA_%'] - fe(f)['FE_medico_%']).abs().mean(), c) for n, f, c in (('FP16', 'orin/fraccion_eyeccion_fp16.csv', '#D98E00'), ('INT8, MinMax*', 'xavier/dic2026/fraccion_eyeccion_int8_orig_minmax.csv', '#7A4E9E'), ('INT8, percentil*', 'xavier/dic2026/fraccion_eyeccion_int8_orig_percentil.csv', '#0B7A75'), ('INT8, entropía', 'orin/fraccion_eyeccion_int8.csv', '#B84A00'))]  # 4,16: celda 260 del Colab
fig = plt.figure(figsize=(6.3, 2.75)); a = fig.add_axes([0.082, 0.155, 0.45, 0.735]); fig.text(0.005, 0.955, "(a) Cada paciente, de FP16 a INT8", fontweight='bold', va='center')
a.axhline(0, color='#BBBBBB', lw=0.8, zorder=1); a.axvline(0, color='#BBBBBB', lw=0.8, zorder=1); K = {'C4E9I1': (0, -9, 'center'), 'A9F3T5': (-6, -3, 'right'), 'C8J7L5': (-6, 2, 'right')}
a.scatter(T.dice, T.fe, s=18, color='#B84A00', alpha=0.55, lw=0, zorder=3); s = T.loc[list(K)]; a.scatter(s.dice, s.fe, s=30, color='#B84A00', edgecolor=TINTA, lw=0.9, zorder=4)
for k, (dx, dy, h) in K.items(): a.annotate(k, (T.dice[k], T.fe[k]), xytext=(dx, dy), textcoords='offset points', ha=h, va='center', fontsize=8.6)
a.set_xlim(-0.215, 0.025); a.set_xticks([-0.20, -0.15, -0.10, -0.05, 0]); a.set_xticklabels(['−0,20', '−0,15', '−0,10', '−0,05', '0']); a.set_ylim(-6.5, 18.5); a.set_yticks([-5, 0, 5, 10, 15]); a.set_yticklabels(['−5', '0', '+5', '+10', '+15']); grid(a); a.set_xlabel("Cambio del Dice medio", labelpad=2); a.set_ylabel("Cambio de la FE (pp)", labelpad=1)
b = fig.add_axes([0.735, 0.155, 0.235, 0.735]); fig.text(0.565, 0.955, "(b) Error de la FE", fontweight='bold', va='center'); b.axvspan(3.0, 3.8, color='#DDE7EE', lw=0, zorder=0); b.text(3.4, -0.62, 'Entre\nexpertos', ha='center', va='center', fontsize=8.4, color='#3C5A70')
for i, (n, v, c) in enumerate(MAE): b.plot([v], [i], 'o', ms=6, color=c, zorder=3); b.text(v + 0.22, i, co(v), va='center', fontweight='bold')
b.set_yticks(range(len(MAE))); b.set_yticklabels([m[0] for m in MAE], color=TINTA); b.set_ylim(len(MAE) - 0.55, -1.0); b.set_xlim(2.4, 7.9); b.set_xticks([3, 4, 5, 6, 7]); grid(b, 'x'); b.tick_params(axis='y', length=0); b.set_xlabel("Media en valor absoluto (pp)", labelpad=2)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT; fig.savefig(os.path.join(dest, 'fig_6_2_dice_fe.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_6_2_dice_fe.pdf'))
