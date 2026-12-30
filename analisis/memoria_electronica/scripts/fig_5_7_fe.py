"""Figuras 5.7 y 5.8 de la memoria de Electrónica: error de la fracción de eyección y de dónde viene con INT8 (entropía).

Fuentes: registros/{orin,xavier/oct2026}/fraccion_eyeccion_*.csv y metricas_calidad_*.csv, y analisis/figuras/datos/xavier_fe_completo.csv
(filas «Colab», predictor de referencia) y curvas_volumen_VI.csv (test32, Orin Nano). 32 pacientes de test.
Uso: python3 fig_5_7_fe.py [carpeta de salida] [carpeta del repositorio]
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
REPO = sys.argv[2] if len(sys.argv) > 2 else os.path.abspath(os.path.join(AQUI, '..', '..', '..'))
from estilo import *
import pandas as pd
plt.rcParams.update({"font.family": "Caladea", "font.size": 9})
C16, CO, CX = '#D98E00', '#B84A00', '#9c4a8f'; sg = lambda v, d=1: f"{v:+.{d}f}".replace('.', ',').replace('-', '−')
R = REPO + '/registros/'; f = lambda pl, p: pd.read_csv(R + ('orin' if pl == 'O' else 'xavier/oct2026') + f'/fraccion_eyeccion_{p}.csv').set_index('paciente').sort_index()
med = f('O', 'fp16')['FE_medico_%']; F16, IO, IX = (f(*k)['FE_IA_%'] for k in (('O', 'fp16'), ('O', 'int8'), ('X', 'int8')))
x = pd.read_csv(REPO + '/analisis/figuras/datos/xavier_fe_completo.csv'); REF = x[x.fuente == 'Colab'].set_index('paciente').FE_pct.reindex(med.index)
r = np.random.RandomState(3)
def grupo(a, k, v, col, lab, ytxt, d=1):
    q1, m, q3 = np.percentile(v, [25, 50, 75]); xs = k - 0.14 + (r.rand(len(v)) - 0.5) * 0.2; a.scatter(xs, v, s=9, color=col, alpha=0.75, lw=0, zorder=3)
    a.plot([k + 0.2] * 2, [q1, q3], color=TINTA, lw=3.2, solid_capstyle='butt', zorder=3); a.plot(k + 0.2, m, 'o', ms=4.6, mfc='white', mec=TINTA, mew=1, zorder=4); a.text(k, ytxt, sg(m, d), ha='center', va='bottom', fontsize=8.8); return xs
f1 = plt.figure(figsize=(6.3, 2.95)); f1.text(0.005, 0.955, "(a) Error de la FE", fontweight='bold', va='center'); f1.text(0.525, 0.955, "(b) FE del experto y del sistema", fontweight='bold', va='center')
a = f1.add_axes([0.078, 0.165, 0.40, 0.71]); a.axhline(0, color='#888888', lw=0.8, zorder=1)
XS = [grupo(a, k, (v - med).values, c, None, 21.3) for k, (v, c) in enumerate(((REF, '#7a7a7a'), (F16, C16), (IO, CO), (IX, CX)))]
for i in range(len(med)): a.plot([XS[1][i], XS[2][i]], [(F16 - med).values[i], (IO - med).values[i]], color='#cfcfcf', lw=0.5, zorder=1)
a.set_xticks(range(4)); a.set_xticklabels(["Ref.", "FP16", "INT8\nOrin", "INT8\nXavier"], color=TINTA); a.tick_params(axis='x', length=0); a.set_xlim(-0.5, 3.5); a.set_ylim(-18, 24.5); a.set_yticks([-10, 0, 10, 20]); a.set_yticklabels(['−10', '0', '+10', '+20']); grid(a); a.set_ylabel("Sistema menos experto (pp)", labelpad=2)
b = f1.add_axes([0.60, 0.165, 0.385, 0.71]); lim = (18, 88)
b.fill_between([lim[0], 50], 50, lim[1], color='#f6d9d0', lw=0, zorder=0); b.fill_between([50, lim[1]], lim[0], 50, color='#e6e6e6', lw=0, zorder=0); b.plot(lim, lim, color='#999999', lw=0.8, zorder=1)
for v, c, m, n in ((F16, C16, 'o', "FP16"), (IO, CO, '^', "INT8, Orin")): b.plot(med, v, m, ms=4.6, mfc=c + 'bb', mec=c, mew=0.6, label=n, zorder=3)
b.text(20, 85.5, "FE baja\nno detectada", fontsize=8.4, va='top', color='#7d3600'); b.text(86, 20.5, "Falsa FE baja", fontsize=8.4, ha='right', va='bottom', color='#4a4a4a')
b.set_xlim(lim); b.set_ylim(lim); b.set_xticks([20, 35, 50, 65, 80]); b.set_yticks([20, 35, 50, 65, 80]); b.set_xlabel("Experto (%)", labelpad=2); b.set_ylabel("Sistema (%)", labelpad=2); b.legend(loc='lower left', bbox_to_anchor=(0.36, 0.14), handletextpad=0.1, fontsize=8.6, borderpad=0)
# ---------- 5.8
cv = pd.read_csv(REPO + '/analisis/figuras/datos/curvas_volumen_VI.csv'); cv.columns = ['conj', 'prec', 'pac', 'f', 'v']; cv = cv[cv.conj == 'test32']; g = cv.groupby(['prec', 'pac']).v; mx, mn = g.max(), g.min(); pM = 100 * (mx['int8'] / mx['fp32'] - 1); pm = 100 * (mn['int8'] / mn['fp32'] - 1)
def inst(p):
    d = pd.read_csv(R + f'orin/metricas_calidad_{p}.csv'); t = d.vol_VI_medico_ml == d.groupby('paciente').vol_VI_medico_ml.transform('max'); return 100 * (1 - d[~t].set_index('paciente').vol_VI_IA_ml / d[t].set_index('paciente').vol_VI_IA_ml).reindex(med.index)
E16, E8 = inst('fp16') - med, inst('int8') - med
f2 = plt.figure(figsize=(6.3, 2.95)); f2.text(0.005, 0.955, "(a) Pérdida de volumen con INT8", fontweight='bold', va='center'); f2.text(0.485, 0.955, "(b) Error según los instantes empleados", fontweight='bold', va='center')
a = f2.add_axes([0.085, 0.165, 0.335, 0.71]); L = (-60, 9); a.plot(L, L, color='#999999', lw=0.8); a.axhline(0, color='#dddddd', lw=0.7, zorder=0); a.axvline(0, color='#dddddd', lw=0.7, zorder=0); a.plot(pM, pm, '^', ms=4.8, mfc=CO + 'bb', mec=CO, mew=0.6, zorder=3); a.plot(pM.median(), pm.median(), 'o', ms=7, mfc='white', mec=TINTA, mew=1.4, zorder=4)
a.set_xlim(L); a.set_ylim(L); a.set_xticks([-50, -25, 0]); a.set_yticks([-50, -25, 0]); a.set_xticklabels(['−50', '−25', '0']); a.set_yticklabels(['−50', '−25', '0']); a.set_xlabel("En el máximo del ciclo (%)", labelpad=2); a.set_ylabel("En el mínimo del ciclo (%)", labelpad=2)
a.annotate("mediana", (pM.median(), pm.median()), xytext=(-31, -6), fontsize=8.6, va='center', arrowprops=dict(arrowstyle='-', lw=0.7, color=TINTA, shrinkB=5))
b = f2.add_axes([0.565, 0.165, 0.425, 0.71]); b.axhline(0, color='#888888', lw=0.8, zorder=1); r = np.random.RandomState(5); X2 = []
for k, (v, c) in enumerate(((E16, C16), (F16 - med, C16), (E8, CO), (IO - med, CO))):
    w = v.clip(lower=-27); X2.append((grupo(b, k + (0.25 if k > 1 else 0), w.values, c, None, 21.3), w.values)); 
for i in (0, 2):
    for j in range(len(med)): b.plot([X2[i][0][j], X2[i + 1][0][j]], [X2[i][1][j], X2[i + 1][1][j]], color='#cfcfcf', lw=0.5, zorder=1)
q = E8.idxmin(); i = list(med.index).index(q); b.annotate(f"{q}: {sg(E8[q])}", (X2[2][0][i], -27), xytext=(0.95, -25.6), fontsize=8.4, ha='center', va='center', arrowprops=dict(arrowstyle='-', lw=0.6, color=TINTA, shrinkB=3))
b.set_xticks([0, 1, 2.25, 3.25]); b.set_xticklabels(["Del\nexperto", "Propios", "Del\nexperto", "Propios"], color=TINTA, fontsize=8.8); b.tick_params(axis='x', length=0); b.set_xlim(-0.5, 3.75); b.set_ylim(-29, 28.5); b.set_yticks([-20, -10, 0, 10, 20]); b.set_yticklabels(['−20', '−10', '0', '+10', '+20']); grid(b); b.set_ylabel("Error de la FE (pp)", labelpad=2)
b.text(0.5, 25.6, "FP16", ha='center', va='bottom', fontweight='bold', color='#8a5f00'); b.text(2.75, 25.6, "INT8", ha='center', va='bottom', fontweight='bold', color=CO)
print('max', round(pM.median(), 1), 'min', round(pm.median(), 1), 'min pierde más', (pm < pM).sum(), '| <50 experto', (med < 50).sum(), 'no detectados FP16', ((med < 50) & (F16 >= 50)).sum(), 'Orin', ((med < 50) & (IO >= 50)).sum(), 'Xavier', ((med < 50) & (IX >= 50)).sum())
s16 = E8 - E16; el = (IO - med - E8) - (F16 - med - E16); u = med.index != q; print('medias seg/elec', round(s16.mean(), 2), round(el.mean(), 2), 'sin', q, round(s16[u].mean(), 2), round(el[u].mean(), 2)); print(pd.DataFrame(dict(med=med, f16=F16, io=IO, ix=IX)).loc[['K5M7V5', 'D1S5T8', 'C5L0R0', 'I4L4V7', 'B0H7V0', 'K5K6N1']])
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    for h, n in ((f1, 'fig_5_7_fe'), (f2, 'fig_5_8_origen')): h.savefig(os.path.join(dest, n + '.png'), dpi=300); h.savefig(os.path.join(dest, n + '.pdf'))
