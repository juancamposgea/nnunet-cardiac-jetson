"""Figura 4.1 de la memoria de Electrónica: la red que se despliega y las operaciones que ejecuta.

Entrada: datos/nnUNetPlans.json (plan del modelo entrenado).
El recuento de operaciones sale del grafo ONNX con cuenta_onnx.py; aquí se deduce del plan y se
comprueba que da lo mismo. Salida: salida/fig_4_1_red.pdf y .png
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from estilo import *
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "Caladea", "font.size": 9})
D = os.path.join(os.path.dirname(OUT.rstrip('/')), 'datos') + '/'
a = json.load(open(D + 'nnUNetPlans.json'))['configurations']['2d']; k = a['architecture']['arch_kwargs']
F = k['features_per_stage']; n = len(F); P = a['patch_size'][0]; R = [P // 2**i for i in range(n)]
c33 = sum(k['n_conv_per_stage']) + sum(k['n_conv_per_stage_decoder'])
OPS = [("Convolución 3×3", c33), ("Convolución transpuesta 2×2", n - 1), ("Convolución 1×1", 1),
       ("Normalización por instancia", c33), ("Activación LeakyReLU", c33), ("Concatenación", n - 1)]
assert [v for _, v in OPS] == [26, 6, 1, 26, 26, 6]        # recuento del grafo ONNX
AZ, VE, GR, RO, NA = '#0072B2', '#009E73', '#6B6B6B', '#c0392b', '#B35900'
VET = '#00664B'

fig, ax = plt.subplots(figsize=(6.3, 3.8)); ax.set_xlim(0, 100); ax.set_ylim(2.4, 62.7); ax.axis('off')
fig.subplots_adjust(0, 0, 1, 1)
def caja(x, y, w, h, t, col, fs=9, fill='1f', **kw):
    ax.add_patch(FancyBboxPatch((x, y - h/2), w, h, boxstyle="round,pad=0,rounding_size=0.7", fc=col + fill, ec=col, lw=1))
    ax.text(x + w/2, y, t, ha='center', va='center', fontsize=fs, color=TINTA, **kw)
def fl(x0, y0, x1, y1, col, ls='-'):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9, ls=ls, mutation_scale=8, shrinkA=0, shrinkB=0))
# ---- U
xe, xd, w, h = 10.5, 41, 16, 4.3
Y = [48.5 - 6.9*i for i in range(n)]
yio = 55.6
ax.text(xe + w/2, 60.6, "Codificador", ha='center', va='center', fontweight='bold', color=AZ)
ax.text(xd + w/2, 60.6, "Decodificador", ha='center', va='center', fontweight='bold', color=VET)
caja(xe, yio, w, h, "Entrada: 1 canal", GR); caja(xd, yio, w, h, "Salida: 4 clases", RO)
fl(xe + w/2, yio - h/2, xe + w/2, Y[0] + h/2, GR); fl(xd + w/2, Y[0] + h/2, xd + w/2, yio - h/2, RO)
ax.text(0.5, 60.6, "(a)", ha='left', va='center', fontweight='bold')
ax.text(0.5, yio, f"{P}×{P}", ha='left', va='center', fontsize=8, color=GR)
xb = (xe + xd)/2
for i in range(n):
    ax.text(0.5, Y[i], f"{R[i]}×{R[i]}", ha='left', va='center', fontsize=8, color=GR)
    if i < n - 1:
        caja(xe, Y[i], w, h, f"{F[i]} mapas", AZ); caja(xd, Y[i], w, h, f"{F[i]} mapas", VE)
        fl(xe + w, Y[i], xd, Y[i], '#8a8a8a', '--')
    else: caja(xb, Y[i], w, h, f"{F[i]} mapas", AZ)
    if i < n - 2:
        fl(xe + w/2, Y[i] - h/2, xe + w/2, Y[i+1] + h/2, AZ); fl(xd + w/2, Y[i+1] + h/2, xd + w/2, Y[i] - h/2, VE)
fl(xe + w/2, Y[-2] - h/2, xb, Y[-1], AZ); fl(xb + w, Y[-1], xd + w/2, Y[-2] - h/2, VE)
ax.text((xe + w + xd)/2, Y[0] + 0.9, "conexión de salto", ha='center', va='bottom', fontsize=8, color=GR)
# ---- panel derecho
x0, x1 = 62.5, 99.5
ax.plot([59.6, 59.6], [3.4, 61.5], color='#d0d0d0', lw=0.8)
ax.text(x0, 60.6, "(b) Cada bloque: dos veces", ha='left', va='center', fontweight='bold')
for y, t, c in ((55.6, "Convolución 3×3", AZ), (49.2, "Normalización por instancia", NA), (42.8, "Activación LeakyReLU", GR)):
    caja(x0, y, x1 - x0, h, t, c)
fl((x0+x1)/2, 55.6 - h/2, (x0+x1)/2, 49.2 + h/2, GR); fl((x0+x1)/2, 49.2 - h/2, (x0+x1)/2, 42.8 + h/2, GR)
ax.text(x0, 35.2, "(c) Operaciones del grafo", ha='left', va='center', fontweight='bold')
yy = 30.2
for t, v in OPS:
    ax.text(x0, yy, t, ha='left', va='center'); ax.text(x1, yy, str(v), ha='right', va='center'); yy -= 4.4
ax.plot([x0, x1], [yy + 2.1]*2, color='#8a8a8a', lw=0.7)
ax.text(x0, yy - 0.2, "Total", ha='left', va='center', fontweight='bold'); ax.text(x1, yy - 0.2, str(sum(v for _, v in OPS)), ha='right', va='center', fontweight='bold')
if __name__ == '__main__':
    fig.savefig(OUT + 'fig_4_1_red.pdf'); fig.savefig(OUT + 'fig_4_1_red.png', dpi=300)
    print('ok', OPS)
