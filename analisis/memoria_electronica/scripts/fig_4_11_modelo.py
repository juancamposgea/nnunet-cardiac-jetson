"""Figura 4.11 de la memoria de Electrónica: los tres términos del modelo de tiempo en dos estudios reales.

Orin Nano, FP16. t_CPU medido en registros/orin/resultados_tiempos_timing_20.json; a = 87 ms por volumen y
c = 13,10 ms por parche, del ajuste sobre los 556 volúmenes de la cohorte de tiempo.
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
from estilo import *
plt.rcParams.update({"font.family": "Caladea", "font.size": 9, "xtick.labelsize": 8.5})
coma = lambda v: f"{v:.1f}".replace('.', ',')
E = [("A2L1N6", "25 instantes\n325 parches", (13.29, 2.17, 4.26)), ("A4A8V9", "30 instantes\n1440 parches", (25.20, 2.60, 18.87))]
C = [('#0072B2', "CPU"), ('#A2467A', "Fijo por volumen"), ('#00805C', "Parches")]
fig = plt.figure(figsize=(6.3, 1.95)); a = fig.add_axes([0.165, 0.2, 0.825, 0.62])
E = E[::-1]  # el estudio largo, arriba: sus tramos dejan sitio a los nombres
for k, (_, r, v) in enumerate(E):
    x = 0; y = 1 - k
    for (c, n), t in zip(C, v):
        a.barh(y, t, left=x, height=0.56, color=c + '30', edgecolor=c, lw=1)
        a.text(x + t/2, y, coma(t), ha='center', va='center', fontsize=8.6 if t > 3 else 8, color=TINTA)
        if k == 0: a.text(x + t/2, y + 0.47, n, ha='center', va='center', fontsize=8.6, color=c, fontweight='bold')
        x += t
    a.text(x + 0.5, y, f"{coma(round(sum(v), 1))} s", ha='left', va='center', fontsize=9, fontweight='bold')
a.set_yticks([1, 0]); a.set_yticklabels([e[1] for e in E], fontsize=8.6, linespacing=1.15); a.tick_params(axis='y', length=0, colors=TINTA)
a.set_xlim(0, 50.5); a.set_ylim(-0.42, 1.62); a.spines['left'].set_visible(False); a.set_xlabel("Tiempo de un estudio (s)", labelpad=2)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    fig.savefig(os.path.join(dest, 'fig_4_11_modelo.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_4_11_modelo.pdf'))
