"""Figura 5.12 de la memoria de Electrónica: qué capas dejó en INT8 cada variante mixta y dónde hace daño el recorte de entropía.

(a) datos/reparto_capas_mixto.csv: precisión real de las 33 convoluciones en tres motores de la Orin Nano.
(b) datos/sim_sensibilidad.csv: caída del Dice (frente a la máscara de FP32) al recortar una sola salida de LeakyReLU, colocada en la
    convolución que la lee (sim_sensibilidad.py). La del final de cada nivel del codificador la lee además el decodificador.
Uso: python3 fig_5_12_mixta.py [carpeta de salida] [carpeta de datos]
"""
import csv, os, re, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI); DAT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(AQUI), 'datos')
from estilo import *
import pandas as pd
plt.rcParams.update({"font.family": "Caladea", "font.size": 9}); C8, C16 = '#B84A00', '#F2C879'
R = [r for r in csv.DictReader(open(os.path.join(DAT, 'reparto_capas_mixto.csv'))) if re.search('Conv|Deconv', r['tipo'])]; P = {e: [r['clase'] for r in R if r['engine'] == e] for e in ('model_int8', 'model_int8_mixto_u3', 'model_int8_mixto_libre')}
N = [r['capa'] for r in R if r['engine'] == 'model_int8']; assert len(N) == 33
def lee(n):      # LeakyReLU que lee cada convolución (None: imagen o concatenación)
    m = re.search(r'/(en|de)coder/stages\.(\d).*convs\.(\d)/all', n)
    if m:
        a, s, c = m[1], int(m[2]), int(m[3])
        return f"{'E' if a == 'en' else 'D'}{s}.0" if c == 1 else (f'E{s - 1}.1' if a == 'en' and s else None)
    t = re.search(r'transpconvs\.(\d)', n); return ('E6.1' if t[1] == '0' else f'D{int(t[1]) - 1}.1') if t else 'D5.1'
L = [lee(n) for n in N]; S = pd.read_csv(os.path.join(DAT, 'sim_sensibilidad.csv')); S = S[S.tipo == 'solo'].pivot(index='nombre', columns='volumen', values='dice_con_FP32'); assert sorted(x for x in L if x) == sorted(S.index) and len(S) == 26
x = np.arange(33); fig = plt.figure(figsize=(6.3, 3.35)); X0, W = 0.135, 0.855
a = fig.add_axes([X0, 0.665, W, 0.215]); fig.text(0.005, 0.965, "(a) Precisión de cada convolución en la Orin Nano", fontweight='bold', va='center')
for k, (e, n) in enumerate((('model_int8', 'INT8'), ('model_int8_mixto_u3', '3 últimas'), ('model_int8_mixto_libre', 'Libre'))):
    for i, c in enumerate(P[e]): a.add_patch(plt.Rectangle((i - 0.46, 2 - k - 0.40), 0.92, 0.80, facecolor=C8 if c == 'INT8' else C16, lw=0))
a.set_xlim(-0.6, 32.6); a.set_ylim(-0.55, 2.55); a.set_yticks([2, 1, 0]); a.set_yticklabels(["INT8", "3 últimas", "Libre"], color=TINTA); a.tick_params(axis='both', length=0); a.set_xticks([])
for s in a.spines.values(): s.set_visible(False)
h = [plt.Rectangle((0, 0), 1, 1, facecolor=c, lw=0) for c in (C8, C16)]; fig.legend(h, ["INT8", "Coma flotante"], loc='center right', bbox_to_anchor=(0.995, 0.965), ncol=2, columnspacing=1.2, handlelength=1, handletextpad=0.4, borderpad=0)
b = fig.add_axes([X0, 0.175, W, 0.375]); fig.text(0.005, 0.605, "(b) Pérdida de Dice al recortar solo la entrada de cada capa (simulación)", fontweight='bold', va='center')
for v, m, d, n in ((S.columns[0], 'o', -0.16, S.columns[0][:6]), (S.columns[1], 'v', 0.16, S.columns[1][:6])):
    y = np.array([np.nan if l is None else 1 - S.loc[l, v] for l in L]); b.vlines(x + d, 0, y, color='#c9a9c5' if m == 'o' else '#d9b38c', lw=1); b.plot(x + d, y, m, ms=4, color='#9c4a8f' if m == 'o' else '#8a4b00', label=n, lw=0)
b.set_xlim(-0.6, 32.6); b.set_ylim(0, 0.108); b.set_yticks([0, 0.02, 0.04, 0.06, 0.08, 0.10]); b.legend(loc='upper left', ncol=1, handletextpad=0.1, borderpad=0); grid(b); b.set_ylabel("Pérdida de Dice", labelpad=3); b.set_xticks([]); b.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}".replace('.', ',') if v else '0'))
def tramo(i, j, t, y=-0.10):
    b.annotate('', (i - 0.4, y), (j + 0.4, y), xycoords=('data', 'axes fraction'), textcoords=('data', 'axes fraction'), arrowprops=dict(arrowstyle='-', lw=1.2, color='#777777', shrinkA=0, shrinkB=0)); b.text((i + j) / 2, y - 0.06, t, transform=b.get_xaxis_transform(), ha='center', va='top', fontsize=8.6)
tramo(0, 13, "Codificador (de 320 × 320 a 5 × 5)"); tramo(14, 32, "Decodificador (de 5 × 5 a 320 × 320)"); b.text(16, -0.36, "Convoluciones de la red, de la entrada a la salida", transform=b.get_xaxis_transform(), ha='center', va='top', fontsize=8.6, color='#555555')
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    fig.savefig(os.path.join(dest, 'fig_5_12_mixta.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_5_12_mixta.pdf'))
