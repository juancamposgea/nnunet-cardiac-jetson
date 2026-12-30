"""Figuras 2.1 y 2.2 de la memoria de Electrónica.

2.1: reparto de bits de cada formato (NVIDIA, Accuracy Considerations; INT8 simétrico de -127 a 127).
2.2: valores simulados (distribución de Laplace con semilla fija), no medidos en la red. Las medidas reales están en la Figura 4.7.
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
from estilo import *
from matplotlib.patches import Rectangle
plt.rcParams.update({"font.family": "Caladea", "font.size": 9})
GR, AZ, NA, VE, RO = '#6B6B6B', '#0072B2', '#B36B00', '#00805C', '#B3261E'
def fig1():
    fig = plt.figure(figsize=(6.3, 2.35)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 37.3); ax.axis('off')
    F = [("FP32", 1, 8, 23, "32 bits"), ("TF32", 1, 8, 10, "19 útiles"), ("FP16", 1, 5, 10, "16 bits"), ("INT8", 0, 0, 0, "8 bits")]
    for k, (n, s, e, m, t) in enumerate(F):
        y = 26.2 - k*7.6; x0 = 9; u = 2.42; ax.text(1, y + 2.3, n, va='center', fontweight='bold', fontsize=9.6)
        tr = [(s, RO, "S"), (e, NA, "Exponente"), (m, AZ, "Mantisa")] if n != "INT8" else [(8, VE, "Entero")]
        x = x0
        for w, c, l in tr:
            for b in range(w): ax.add_patch(Rectangle((x + b*u, y), u, 4.6, fc=c + '2a', ec=c, lw=0.7))
            ax.text(x + w*u/2, y + 2.3, l + (f", {w}" if w > 1 else ''), ha='center', va='center', fontsize=8.6 if w > 4 else 8, bbox=dict(fc='white', ec='none', pad=0.8, alpha=0.9) if w > 1 else None); x += w*u
        if n == "TF32": ax.add_patch(Rectangle((x, y), 13*u, 4.6, fc='none', ec='#aaaaaa', lw=0.7, ls=(0, (3, 2)))); ax.text(x + 13*u/2, y + 2.3, "13 bits no empleados", ha='center', va='center', fontsize=8.4, color=GR)
        ax.text(99, y + 2.3, t, ha='right', va='center', fontsize=8.8, color=TINTA)
    ax.text(9, 35.3, "Más exponente: más rango.  Más mantisa: más detalle.", va='center', fontsize=9, color=GR)
    return fig
def fig2():
    r = np.random.RandomState(7); v = np.abs(np.concatenate([r.laplace(0, 1.0, 60000), r.uniform(8, 16, 60)])); v = v[v < 16]; fig = plt.figure(figsize=(6.3, 2.7))
    for k, (T, tit) in enumerate(((16, "(a) Umbral en el máximo"), (5, "(b) Umbral más bajo"))):
        a = fig.add_axes([0.115 + k*0.47, 0.2, 0.4, 0.6]); s = T/10
        a.hist(v, bins=np.arange(0, 16.2, 0.2), color=C_REF, alpha=0.45, lw=0); a.set_yscale('log'); a.set_ylim(0.6, 4e5); a.set_xlim(0, 16.8)
        for q in range(11): a.plot([q*s, q*s], [0.6, 2.4e4], color=AZ, lw=0.7, zorder=3)
        a.axvline(T, ymax=0.865, color=RO, lw=1.4, zorder=4); a.text(T - 0.15 if k == 0 else T + 0.3, 1.1e5, "Umbral", color=RO, ha='right' if k == 0 else 'left', va='center', fontsize=8.8)
        if k: a.axvspan(T, 16.8, ymax=0.79, color=RO, alpha=0.08, lw=0); a.text(11, 5e3, "Valores\nrecortados a 5", ha='center', va='center', fontsize=8.6, color=RO, linespacing=1.1)
        fig.text(0.012 + k*0.553, 0.955, tit, fontweight='bold', va='center'); fig.text(0.012 + k*0.553, 0.875, "Niveles separados: mayor redondeo" if k == 0 else "Niveles próximos, con recorte", va='center', fontsize=8.8, color=GR)
        a.set_yticks([1, 1e2, 1e4]); a.set_yticklabels(['1', '100', '10 000']) if k == 0 else a.set_yticklabels([]); a.minorticks_off(); a.set_xticks([0, 5, 10, 15]); a.set_xlabel("Valor absoluto", labelpad=1)
        if k == 0: a.set_ylabel("Número de valores", labelpad=2)
    return fig
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    for n, g in (('fig_2_1_formatos', fig1), ('fig_2_2_umbral', fig2)):
        F = g(); F.savefig(os.path.join(dest, n + '.png'), dpi=300); F.savefig(os.path.join(dest, n + '.pdf'))
