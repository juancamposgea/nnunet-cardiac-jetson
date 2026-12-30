"""Figura 4.10 de la memoria de Electrónica: cómo se mide el tiempo y la potencia.

(a) Ventanas reales de la campaña de potencia de la Orin Nano del 6-10-2026 (registros/orin/ventanas_potencia.json).
(b) Medianas por etapa de un volumen en FP16 en la Orin Nano (registros/orin/resultados_tiempos_timing_20.json).
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
from estilo import *
plt.rcParams.update({"font.family": "Caladea", "font.size": 9})
fig = plt.figure(figsize=(6.3, 2.75)); GR = '#6B6B6B'
fig.text(0.004, 0.955, "(a) Una campaña de potencia: Orin Nano, 6 de octubre de 2026", fontweight='bold', va='center')
a = fig.add_axes([0.012, 0.635, 0.976, 0.2])
V = [("Reposo", 0, 20, '#8a8a8a'), ("FP32, 100 volúmenes", 27, 187, C_FP32), ("FP16, 100 volúmenes", 207, 343, '#B36B00'), ("INT8, 100 volúmenes", 364, 499, '#B84A00')]
for i, f in ((20, 27), (187, 207), (343, 364), (499, 514)): a.plot([i, f], [0, 0], color='#bbbbbb', lw=1, zorder=1)
for n, i, f, c in V:
    a.barh(0, f - i, left=i, height=0.8, color=c + '30' if len(c) == 7 else c, edgecolor=c, lw=1, zorder=2)
    a.text((i + f)/2, 0 if n != "Reposo" else 0.72, n, ha='center', va='center', fontsize=8.6, color=TINTA)
a.annotate("Pausa, carga y\ncalentamiento", xy=(197, -0.05), xytext=(197, 1.02), ha='center', va='center', fontsize=8, color=GR, linespacing=1.05, arrowprops=dict(arrowstyle='-', color=GR, lw=0.7, shrinkB=0))
a.set_xlim(-3, 515); a.set_ylim(-0.5, 1.3); a.set_yticks([]); a.spines['left'].set_visible(False); a.set_xticks(range(0, 501, 100)); a.set_xlabel("Tiempo (s)", labelpad=1)
fig.text(0.004, 0.4, "(b) Etapas de un volumen: Orin Nano, FP16", fontweight='bold', va='center')
b = fig.add_axes([0.012, 0.165, 0.976, 0.13]); x = 0
for n, t, c, d in (("Preprocesado", 0.968, '#0072B2', True), ("Inferencia", 0.373, '#00805C', True), ("Reconversión", 0.052, '#A2467A', False)):
    b.barh(0, t, left=x, height=0.8, color=c + '30', edgecolor=c, lw=1)
    if d: b.text(x + t/2, 0, n, ha='center', va='center', fontsize=8.6)
    else: b.annotate(n, xy=(x + t/2, 0.4), xytext=(x + t/2, 1.0), ha='center', va='center', fontsize=8.6, arrowprops=dict(arrowstyle='-', color=GR, lw=0.7, shrinkB=0, shrinkA=1))
    x += t
b.barh(0, 0.17, left=x, height=0.8, color='white', edgecolor=GR, lw=1, ls=(0, (3, 2))); b.text(x + 0.185, 0.06, "Guardar la\nmáscara, fuera", ha='left', va='center', fontsize=8, color=GR, linespacing=0.95)
b.set_xlim(-0.01, 1.83); b.set_ylim(-0.62, 1.1); b.set_yticks([]); b.spines['left'].set_visible(False); b.set_xticks([0, 0.5, 1, 1.5]); b.set_xticklabels(['0', '0,5', '1', '1,5']); b.set_xlabel("Tiempo (s)", labelpad=1)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    fig.savefig(os.path.join(dest, 'fig_4_10_medida.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_4_10_medida.pdf'))
