"""Figura 4.7 de la memoria de Electrónica: el umbral que elige cada calibrador INT8.

datos/activaciones.npz: histogramas de |activación| de cada salida de la red (ONNX Runtime, FP32) sobre los 235 cortes de
calibración, junto con los umbrales leídos de las cachés de calibración de la Xavier NX (escala × 127).
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
from estilo import *
plt.rcParams.update({"font.family": "Caladea", "font.size": 9, "xtick.labelsize": 8.5, "mathtext.fontset": "stix"})
D = np.load(os.path.join(os.path.dirname(AQUI), 'datos', 'activaciones.npz'), allow_pickle=True)
ks = [str(k) for k in D['ks']]; E, P, M, H, tot = D['E'], D['P'], D['M'], D['H'], D['tot']
C = {'Entropía': '#B84A00', 'Percentil': '#0072B2', 'MinMax': '#6B6B6B'}
CAPA = '/decoder/stages.5/convs/convs.0/all_modules/nonlin/LeakyRelu_output_0'
fig = plt.figure(figsize=(6.3, 2.75))
# (a)
a = fig.add_axes([0.098, 0.165, 0.372, 0.68]); i = ks.index(CAPA); nb = H.shape[1]; w = 1.1*M[i]/nb; g = 40
h = H[i].reshape(-1, g).sum(1)/tot[i]*100; x = np.arange(len(h))*g*w
a.bar(x, h, width=g*w, align='edge', color='#c9c9c9', lw=0); a.set_yscale('log'); ymin = 1e-5; a.set_ylim(ymin, 3e3); a.set_xlim(0, 1.12*M[i])
for n, v in (('Entropía', E[i]), ('Percentil', P[i]), ('MinMax', M[i])):
    a.plot([v, v], [ymin, 130], color=C[n], lw=1.4, ls={'Entropía': '-', 'Percentil': '--', 'MinMax': ':'}[n]); a.text(v, 200, n + '\n' + f"{v:.1f}".replace('.', ','), ha='center', va='bottom', color=C[n], fontsize=8.4, linespacing=1.05)
a.set_xlabel("Valor absoluto de la salida"); a.set_ylabel("Valores (%)", labelpad=1)
t = [v for v in (1e-6, 1e-4, 1e-2, 1, 100) if v >= ymin]; a.set_yticks(t); a.set_yticklabels([{1e-6: '0,000001', 1e-4: '0,0001', 1e-2: '0,01', 1: '1', 100: '100'}[v] for v in t]); a.minorticks_off()
fig.text(0.004, 0.95, "(a) Una capa de la red", fontweight='bold', va='center')
# (b)
b = fig.add_axes([0.575, 0.165, 0.42, 0.68]); tipos = [('Convolución', 'conv/Conv_output'), ('Normalización', 'InstanceNorm'), ('LeakyReLU', 'LeakyRelu')]
for j, (n, p) in enumerate(tipos):
    s = [k for k, q in enumerate(ks) if p in q]
    for d, nom, U, mk in ((-0.19, 'Entropía', E, 'o'), (0.19, 'Percentil', P, 's')):
        v = np.sort(U[s]/M[s]*100); xx = j + d + np.linspace(-0.11, 0.11, len(v))
        b.scatter(xx, v, s=9, marker=mk, color=C[nom], alpha=0.75, lw=0, zorder=3); b.plot([j + d - 0.15, j + d + 0.15], [np.median(v)]*2, color=C[nom], lw=2, zorder=4)
b.axhline(100, color=C['MinMax'], lw=1.2, ls=':'); b.text(2.47, 107, "MinMax", ha='right', va='bottom', fontsize=8.4, color=C['MinMax'])
b.set_xticks(range(3)); b.set_xticklabels([n for n, _ in tipos]); b.tick_params(axis='x', length=0); b.set_xlim(-0.5, 2.5); b.set_ylim(0, 125); b.set_yticks([0, 25, 50, 75, 100]); b.set_ylabel("Umbral (% del máximo)"); grid(b)
b.scatter([-0.4], [116], s=14, marker='o', color=C['Entropía'], lw=0); b.text(-0.32, 116, "Entropía", va='center', fontsize=8.4, color=C['Entropía']); b.scatter([0.33], [116], s=14, marker='s', color=C['Percentil'], lw=0); b.text(0.41, 116, "Percentil", va='center', fontsize=8.4, color=C['Percentil'])
fig.text(0.5, 0.95, "(b) Las 26 capas de cada tipo", fontweight='bold', va='center')
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    fig.savefig(os.path.join(dest, 'fig_4_7_calibradores.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_4_7_calibradores.pdf'))
