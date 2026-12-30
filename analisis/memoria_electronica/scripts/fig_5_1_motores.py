"""Figura 5.1 de la memoria de Electrónica: latencia de cada motor y tiempo de carga según el orden.

(a) Mediana de «GPU Compute Time» de trtexec: registros/orin/log_perfil_*.txt y registros/xavier/oct2026/log_lat_*.txt.
(b) tiempos_carga_engine_s de resultados_tiempos_*.json (15-9, 21-9 y 18-10-2026), tiempos_timing20_dic.json (18-12-2026)
    y analisis/figuras/datos/xavier_t20_inv.json (23-10-2026). El primer valor de cada lista es el primer motor que se cargó.
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
from estilo import *
plt.rcParams.update({"font.family": "Caladea", "font.size": 9})
coma = lambda v, d=1: f"{v:.{d}f}".replace('.', ',')
P = {"FP32": (C_FP32, 'o'), "FP16": ('#B36B00', 's'), "INT8": ('#B84A00', '^')}
LAT = {"Orin Nano": (21.20, 10.76, 10.52), "Xavier NX": (57.60, 24.60, 21.50)}
CAR = {"Orin Nano": [[("FP32", 0.366), ("FP16", 0.115), ("INT8", 0.079)], [("FP32", 2.453), ("FP16", 0.909), ("INT8", 0.542)]],
       "Xavier NX": [[("FP32", 20.78), ("FP16", 0.607), ("INT8", 0.214)], [("FP32", 12.198), ("FP16", 0.289), ("INT8", 0.355)],
                     [("INT8", 47.521), ("FP16", 1.938), ("FP32", 0.776)], [("FP16", 12.343), ("INT8", 0.180), ("INT8", 0.350), ("INT8", 0.210)]]}
fig = plt.figure(figsize=(6.3, 2.75))
fig.text(0.005, 0.95, "(a) Latencia de un parche", fontweight='bold', va='center'); fig.text(0.5, 0.95, "(b) Tiempo de carga del motor", fontweight='bold', va='center')
a = fig.add_axes([0.105, 0.17, 0.335, 0.68]); y = 0; tk = []
for pl, v in LAT.items():
    for n, t in zip(P, v):
        c = P[n][0]; a.barh(-y, t, height=0.72, color=c + '30', edgecolor=c, lw=1); a.text(t + 1, -y, f"{n}  {coma(t)}", va='center', ha='left', fontsize=8.8); y += 1
    tk.append(-(y - 2)); y += 0.7
a.set_yticks(tk); a.set_yticklabels(["Orin\nNano", "Xavier\nNX"], color=TINTA); a.tick_params(axis='y', length=0); a.spines['left'].set_visible(False); a.set_xlim(0, 80); a.set_xticks([0, 20, 40, 60]); a.set_xlabel("Tiempo de GPU (ms)", labelpad=2)
b = fig.add_axes([0.655, 0.17, 0.335, 0.62]); F = [("Orin Nano", 0), ("Orin Nano", 1), ("Xavier NX", 0), ("Xavier NX", 1)]
for k, (pl, q) in enumerate(F):
    pts = sorted([(n, t) for c in CAR[pl] for n, t in (c[:1] if q == 0 else c[1:])], key=lambda z: z[1]); off = np.linspace(-0.2, 0.2, len(pts)) if len(pts) > 1 else [0]
    for (n, t), d in zip(pts, off): b.plot(t, -k + d, P[n][1], ms=5.2, mfc=P[n][0] + 'aa', mec=P[n][0], mew=0.8, zorder=3)
b.axhline(-1.5, color='#cccccc', lw=0.7)
for n, (c, m) in P.items(): b.plot([], [], m, ms=5.2, mfc=c + 'aa', mec=c, label=n)
b.set_xscale('log'); b.set_xlim(0.05, 90); b.set_xticks([0.1, 1, 10]); b.set_xticklabels(['0,1', '1', '10']); b.minorticks_off(); b.set_ylim(-3.5, 0.5); b.xaxis.grid(True, color=REJ, lw=0.6); b.set_axisbelow(True)
b.set_yticks([0, -1, -2, -3]); b.set_yticklabels(["Orin, el primero", "Orin, los demás", "Xavier, el primero", "Xavier, los demás"], color=TINTA); b.tick_params(axis='y', length=0); b.set_xlabel("Segundos (escala logarítmica)", labelpad=2)
b.legend(loc='lower center', bbox_to_anchor=(0.36, 0.985), ncol=3, handletextpad=0.1, columnspacing=1.0, fontsize=8.6, borderpad=0)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    fig.savefig(os.path.join(dest, 'fig_5_1_motores.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_5_1_motores.pdf'))
