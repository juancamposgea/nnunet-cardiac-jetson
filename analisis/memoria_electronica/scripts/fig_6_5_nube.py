"""Figura 6.5 de la memoria de Electrónica: tiempo de un estudio en las placas y en un servidor con una T4, según la velocidad de subida.

Medianas de la cohorte de test (Tabla 5.13). Tamaño de un estudio: mediana de 20 estudios (1,9 MB por instante, 16 bits sin comprimir) por 28 instantes, 53 MB.
Uso: python3 fig_6_5_nube.py [carpeta de salida]
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
from estilo import *
plt.rcParams.update({"font.family": "Caladea", "font.size": 9}); MB = 53
F = [('Orin Nano, FP16', 0, 29.0, '#0B7A75'), ('Xavier NX, FP16', 0, 40.0, '#A2467A')] + [(f'Servidor con T4, {v} Mb/s', MB * 8 / v, 18.4, '#8A8A8A') for v in (1000, 100, 20)]
fig = plt.figure(figsize=(6.3, 1.95)); a = fig.add_axes([0.285, 0.31, 0.655, 0.67])
for y, (n, s, c, col) in enumerate(F):
    yy = y + (0.35 if y > 1 else 0); a.barh(yy, s, height=0.62, color='#F0B35E', lw=0); a.barh(yy, c, left=s, height=0.62, color=col, lw=0); a.text(s + c + 0.6, yy, f"{s + c:.0f} s", va='center', fontweight='bold')
a.axvline(29.0, color='#0B7A75', lw=0.8, ls=(0, (4, 3)), zorder=0); a.set_yticks([0, 1, 2.35, 3.35, 4.35]); a.set_yticklabels([f[0] for f in F], color=TINTA); a.tick_params(axis='y', length=0); a.set_ylim(4.8, -0.45); a.set_xlim(0, 46); a.set_xticks([0, 10, 20, 30, 40]); grid(a, 'x'); a.set_xlabel("Segundos por estudio", labelpad=2)
fig.legend([plt.Rectangle((0, 0), 1, 1, facecolor=c, lw=0) for c in ('#F0B35E', '#0B7A75', '#A2467A', '#8A8A8A')], ['Subir el estudio', 'Procesar, Orin Nano', 'Procesar, Xavier NX', 'Procesar, T4'], loc='lower center', bbox_to_anchor=(0.55, -0.01), ncols=4, handlelength=1, handletextpad=0.4, columnspacing=1.2, borderpad=0, fontsize=8.6)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT; fig.savefig(os.path.join(dest, 'fig_6_5_nube.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_6_5_nube.pdf'))
