"""Figura 5.10 de la memoria de Electrónica: calidad y FE del INT8 de la Xavier NX según el calibrador.

Fuentes: registros/xavier/oct2026 (FP16 e INT8 por entropía) y registros/xavier/dic2026 (percentil, MinMax y las dos entropías con
otros datos). El percentil con FP16 habilitado es de la sesión del 27-12-2026 (registros/xavier/dic2026_int8_fp16). 32 pacientes de test, 64 instantes anotados.
Uso: python3 fig_5_10_calibradores.py [carpeta de salida] [carpeta del repositorio]
"""
import os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
REPO = sys.argv[2] if len(sys.argv) > 2 else os.path.abspath(os.path.join(AQUI, '..', '..', '..'))
N27 = REPO + '/registros/xavier/dic2026_int8_fp16/'
from estilo import *
import pandas as pd
plt.rcParams.update({"font.family": "Caladea", "font.size": 9}); X = REPO + '/registros/xavier/'
CE, CP, CM, C16, CN = '#9c4a8f', '#0072B2', '#6B6B6B', '#D98E00', '#00805C'
A = {'FP16': 'oct2026/{}_fp16.csv', 'Entropía': 'oct2026/{}_int8.csv', 'Percentil': 'dic2026/{}_int8_orig_percentil.csv', 'MinMax': 'dic2026/{}_int8_orig_minmax.csv', 'Nuevo': N27 + '{}_int8_percentil_fp16.csv', 'v2': 'dic2026/{}_int8_v2_entropy.csv', 'v3': 'dic2026/{}_int8_v3_entropy.csv'}
D = {k: (lambda d: d.assign(frame=d.frame.astype(int)))(pd.read_csv(os.path.join(X, f.format('metricas_calidad')))).set_index(['paciente', 'frame']).sort_index()[['dice_VI', 'dice_MYO', 'dice_VD']].mean(axis=1) for k, f in A.items()}
F = {k: (lambda d: d['FE_IA_%'] - d['FE_medico_%'])(pd.read_csv(os.path.join(X, f.format('fraccion_eyeccion'))).set_index('paciente').sort_index()) for k, f in A.items()}
sg = lambda v, d: f"{v:+.{d}f}".replace('.', ',').replace('-', '−') if round(v, d) != 0 else '0' + (',' + '0' * d if d else ''); r = np.random.RandomState(3)
def grupo(a, k, v, col, mk, ytxt, d):
    q1, m, q3 = np.percentile(v, [25, 50, 75]); xs = k - 0.14 + (r.rand(len(v)) - 0.5) * 0.24; a.scatter(xs, v, s=9, marker=mk, color=col, alpha=0.7, lw=0, zorder=3)
    a.plot([k + 0.2] * 2, [q1, q3], color=TINTA, lw=3.2, solid_capstyle='butt', zorder=3); a.plot(k + 0.2, m, 'o', ms=4.6, mfc='white', mec=TINTA, mew=1, zorder=4); a.text(k + 0.03, ytxt, sg(m, d), ha='center', va='bottom', fontsize=8.8)
fig = plt.figure(figsize=(6.3, 3.05)); fig.text(0.005, 0.955, "(a) Cambio de Dice frente a FP16", fontweight='bold', va='center'); fig.text(0.565, 0.955, "(b) Error de la FE", fontweight='bold', va='center')
a = fig.add_axes([0.088, 0.17, 0.455, 0.705]); a.axhline(0, color='#888888', lw=0.8, zorder=1); a.axvspan(3.5, 5.5, color='#f3f3f3', lw=0, zorder=0)
for k, (n, c, mk) in enumerate((('Entropía', CE, 'o'), ('Percentil', CP, 's'), ('Nuevo', CN, 'D'), ('MinMax', CM, '^'), ('v2', CE, 'o'), ('v3', CE, 'o'))): v = (D[n] - D['FP16']).values; assert len(v) == 64; grupo(a, k, v, c, mk, 0.035, 3)
a.set_xticks(range(6)); a.set_xticklabels(["Entro-\npía", "Percen-\ntil", "Percen-\ntil, FP16", "MinMax", "Ventana\ndesliz.", "Fabric.\ndel test"], color=TINTA, fontsize=8.2); a.tick_params(axis='x', length=0); a.set_xlim(-0.5, 5.5); a.set_ylim(-0.455, 0.075); a.set_yticks([0, -0.1, -0.2, -0.3, -0.4]); a.set_yticklabels(['0', '−0,1', '−0,2', '−0,3', '−0,4']); grid(a); a.set_ylabel("Dice medio, INT8 menos FP16", labelpad=2)
a.text(1.5, -0.425, "mismos 235 cortes", ha="center", va="center", fontsize=8.4, color="#555555"); a.text(4.5, -0.425, "otros datos", ha="center", va="center", fontsize=8.4, color="#555555")
b = fig.add_axes([0.625, 0.17, 0.370, 0.705]); b.axhline(0, color='#888888', lw=0.8, zorder=1)
for k, (n, c, mk) in enumerate((('FP16', C16, 'D'), ('Entropía', CE, 'o'), ('Percentil', CP, 's'), ('Nuevo', CN, 'D'), ('MinMax', CM, '^'))): grupo(b, k, F[n].values, c, mk, 21.3, 1)
b.set_xticks(range(5)); b.set_xticklabels(["FP16", "Entro-\npía", "Percen-\ntil", "Percen-\ntil, FP16", "Min-\nMax"], color=TINTA, fontsize=8.2); b.tick_params(axis='x', length=0); b.set_xlim(-0.5, 4.5); b.set_ylim(-18, 24.5); b.set_yticks([-10, 0, 10, 20]); b.set_yticklabels(['−10', '0', '+10', '+20']); grid(b); b.set_ylabel("Sistema menos experto (pp)", labelpad=1)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    fig.savefig(os.path.join(dest, 'fig_5_10_calibradores.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_5_10_calibradores.pdf'))
