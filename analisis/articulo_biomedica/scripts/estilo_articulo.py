"""Estilo de las figuras del articulo de Biomedica (rotulos en ingles)."""
import glob, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
for f in glob.glob('/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrepagella-*.otf'): fm.fontManager.addfont(f)
plt.rcParams.update({
 'font.family': 'TeX Gyre Pagella', 'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9.5, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
 'mathtext.fontset': 'custom', 'mathtext.rm': 'TeX Gyre Pagella', 'mathtext.it': 'TeX Gyre Pagella:italic', 'mathtext.bf': 'TeX Gyre Pagella:bold',
 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#555555', 'axes.linewidth': .6, 'xtick.color': '#555555', 'ytick.color': '#555555',
 'xtick.labelcolor': '#1a1a1a', 'ytick.labelcolor': '#1a1a1a',
 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.labelcolor': '#1a1a1a', 'text.color': '#1a1a1a',
 'pdf.fonttype': 42, 'axes.unicode_minus': True, 'legend.frameon': False, 'savefig.dpi': 200})
TI, GR, REJ = '#1a1a1a', '#5f5f5f', '#e8e8e8'
AZ, CE = '#0072B2', '#56B4E9'          # cohortes: test (relleno) y cribado (hueco)
NA, NAO = '#D55E00', '#a84700'         # solo para lo que hay que mirar: errores de mas de 10 pp y fallos
VI_, NV_ = '#009E73', '#CC79A7'        # fabricantes vistos y no vistos en el entrenamiento
W1, W2 = 5.31, 7.09                    # \textwidth y \fulllength de MDPI (pulgadas)
AQUI = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('SALIDA', os.path.join(AQUI, '..', 'salida')) + os.sep; os.makedirs(OUT, exist_ok=True)
NII = os.environ.get('NIFTI_CASOS', os.path.join(AQUI, '..', 'nifti')) + os.sep   # imagenes, anotaciones y mascaras de los casos dibujados (no incluidas: ver ../README.md)
PNG = os.environ.get('PNG_DIR', '')
def grid(ax, axis='y'): getattr(ax, axis + 'axis').grid(True, color=REJ, linewidth=.6); ax.set_axisbelow(True)
def panel(ax, l, x=-.02, y=1.04, **k): ax.text(x, y, f'({l})', transform=ax.transAxes, fontweight='bold', fontsize=9.5, ha='right', va='bottom', **k)
sg = FuncFormatter(lambda v, p: '0' if abs(v) < 1e-9 else ('+' if v > 0 else '−') + f'{abs(v):g}')
def margen(ax, y, t='Median', x=-.03): ax.text(x, y, t, transform=ax.get_yaxis_transform(), ha='right', va='bottom', fontsize=9, color=GR, style='italic')   # rotulo fuera del panel
def s1(v, k=1): return ('+' if v > 0 else '−') + f'{abs(v):.{k}f}'
def caja(ax, x, pos, color, w=.5, m='o', ms=2.4, relleno=True, seed=0, alpha=.6, ec=None):
    x = np.asarray(x, float)
    ax.boxplot([x], positions=[pos], widths=w, showfliers=False, patch_artist=True, boxprops=dict(fc=color + '26', ec=color, lw=.9), medianprops=dict(color=TI, lw=1.4),
               whiskerprops=dict(color=color, lw=.9), capprops=dict(color=color, lw=.9))
    j = np.random.default_rng(seed).uniform(-.28, .28, len(x)) * w
    ax.plot(pos + j, x, m, ms=ms, mfc=color if relleno else 'white', mec=color, mew=0 if relleno else .5, alpha=alpha, zorder=3)
def save(fig, n):
    fig.savefig(OUT + n + '.pdf')
    if PNG: fig.savefig(os.path.join(PNG, n + '.png'), dpi=200)
    plt.close(fig); print('ok', n)
LEYC = lambda **k: [Line2D([], [], ls='', marker='o', ms=4.4, color=AZ, label='Test (32)'), Line2D([], [], ls='', marker='s', ms=4.2, mfc='white', mec=AZ, mew=.9, label='Screening (136)')]
