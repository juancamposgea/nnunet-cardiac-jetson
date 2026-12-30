"""Figura 7.1 de la memoria de Electrónica: resultado principal de cada objetivo. Las cifras proceden de los Capítulos 4 a 6.
Uso: python3 fig_7_1_objetivos.py [carpeta de salida]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from estilo import *
from matplotlib.patches import FancyBboxPatch, Circle
plt.rcParams['font.family'] = ['Caladea']
AZ, NA, GR = '#0072B2', '#D55E00', '#6B6B6B'
T = (('Exportar, cuantizar y validar', '0,939', 'de Dice medio con el modelo original, igual\nen las dos placas; la diferencia es del pipeline', 'Sección 5.3'),
     ('Programa de inferencia autónomo', '230 líneas', 'de Python, aproximadamente; del estudio\ncompleto a la FE, sin las librerías de nnU-Net', 'Sección 4.8'),
     ('Impacto en la segmentación y en la FE', '31 de 32', 'pacientes en la categoría del experto con\nFP16; 27 y 28 con INT8 y entropía', 'Secciones 5.4 a 5.7'),
     ('Tiempo, temperatura y energía', '42 y 70 s', 'por estudio con FP16 (mediana), y 354 y 559 J,\nen la Orin Nano y la Xavier NX', 'Secciones 5.8 y 5.11'),
     ('Comparación entre las dos placas', '1,7 veces', 'el tiempo de la Orin Nano requiere la\nXavier NX con FP16; la calidad es la misma', 'Sección 6.5'),
     ('Utilidad frente a un centro de datos', '1,5 y 2,1 veces', 'el tiempo de la Tesla T4 (Orin Nano y\nXavier NX), sin conexión ni envío de imágenes', 'Secciones 5.10 y 6.6'),
     ('Documentar y difundir', 'En curso', 'código y registros de medida publicados; manuscrito científico, en preparación', 'Sección 7.1'))
AN, AL, SE = 3.13, 1.16, .10; H = 3 * AL + .92 + 3 * SE + .04
fig = plt.figure(figsize=(6.4, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 6.4), ylim=(0, H), aspect='equal'); ax.axis('off')
for i, (ti, n, tx, sec) in enumerate(T):
    ult = i == 6; w = 2 * AN + SE if ult else AN; h = .92 if ult else AL; x = .02 + (i % 2) * (AN + SE); y = H - .02 - (i // 2) * (AL + SE) - h; c, fo = (NA, '#fdf3ec') if ult else (AZ, '#eef5fa')
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.07', fc=fo, ec=c, lw=1, ls=(0, (4, 2)) if ult else '-'))
    ax.add_patch(Circle((x + .2, y + h - .2), .115, fc=c, ec='none')); ax.text(x + .2, y + h - .207, str(i + 1), color='white', fontsize=9.5, fontweight='bold', ha='center', va='center')
    ax.text(x + .4, y + h - .2, ti, fontsize=9.5, fontweight='bold', va='center'); ax.text(x + .4, y + h - .52, n, fontsize=14, fontweight='bold', color='#a63f00' if ult else c, va='center')
    ax.text(x + w - .1, y + h - .52, sec, fontsize=8.5, color=GR, ha='right', va='center'); ax.text(x + .4, y + (.18 if ult else .25), tx, fontsize=9, va='center', linespacing=1.25)
dest = sys.argv[1] if len(sys.argv) > 1 else OUT
for k_ in ('png', 'pdf'): fig.savefig(os.path.join(dest, 'fig_7_1_objetivos.' + k_), dpi=300)
