"""Figura 5.17 de la memoria de Electrónica: tiempo de un estudio en la Tesla T4 y en las dos placas, cohorte de test.

Fuentes: analisis/figuras/datos/colab_test_desglose.json (T4, nnU-Net en PyTorch, sin espejo; sin los tres volúmenes de calentamiento),
registros/{orin,xavier/oct2026}/resultados_tiempos_test_completo.json y los ajustes del modelo de tiempo (Tabla 5.12). No se cuenta la escritura.
Uso: python3 fig_5_17_t4.py [carpeta de salida] [carpeta del repositorio]
"""
import json, os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
REPO = sys.argv[2] if len(sys.argv) > 2 else os.path.abspath(os.path.join(AQUI, '..', '..', '..'))
from estilo import *
import pandas as pd
plt.rcParams.update({"font.family": "Caladea", "font.size": 9}); co = lambda v, d=1: f"{v:.{d}f}".replace('.', ','); PPS = json.load(open(REPO + '/analisis/figuras/datos/pps.json'))
def lee(f, c):
    m = pd.DataFrame(json.load(open(REPO + '/registros/' + f))['mediciones']); m['pac'] = m.case_id.str[:6]; m['np'] = m.n_slices * m.pac.map(PPS[c]); return m
c = pd.DataFrame(json.load(open(REPO + '/analisis/figuras/datos/colab_test_desglose.json'))['mediciones']).iloc[3:]; c['cpu'] = c.t_lectura_s + c.t_preprocesado_s + c.t_reconversion_s; T4 = c.groupby('paciente').agg(cpu=('cpu', 'sum'), inf=('t_inferencia_s', 'sum'), lec=('t_lectura_s', 'sum'), pre=('t_preprocesado_s', 'sum'), rec=('t_reconversion_s', 'sum'), n=('caso', 'size')); T4['tot'] = T4.cpu + T4.inf
P = {}
for pl, d in (('Orin Nano', 'orin'), ('Xavier NX', 'xavier/oct2026')):
    t, m = lee(d + '/resultados_tiempos_timing_20.json', 't20'), lee(d + '/resultados_tiempos_test_completo.json', 'test')
    for p in ('fp32', 'fp16', 'int8'):
        q = t[t.engine == p].iloc[1 if (pl[0], p) == ('X', 'fp16') else 0:]; b, a = np.polyfit(q.np, q.t_inferencia_s, 1); q = m[m.engine == p].copy(); q['est'] = a + b * q.np; q['cpu'] = q.t_preprocesado_s + q.t_reconversion_s
        P[pl, p] = q.groupby('pac').agg(cpu=('cpu', 'sum'), inf=('t_inferencia_s', 'sum'), est=('est', 'sum'), np_=('np', 'sum')).reindex(T4.index)
V, CPU, ORI = '#00805C', '#B5B5B5', '#E8C98F'
fig = plt.figure(figsize=(6.3, 2.75)); fig.text(0.005, 0.955, "(a) Tiempo de un estudio", fontweight='bold', va='center'); a = fig.add_axes([0.135, 0.165, 0.475, 0.665]); y = 0; yt = []; yl = []
a.barh(y, T4.cpu.mean(), color=CPU, height=0.72, lw=0); a.barh(y, T4.inf.mean(), left=T4.cpu.mean(), color=V, height=0.72, lw=0); a.text(T4.cpu.mean() / 2, y, co(T4.cpu.mean()), ha='center', va='center', fontsize=8.6); a.text(T4.cpu.mean() + T4.inf.mean() / 2, y, co(T4.inf.mean()), ha='center', va='center', fontsize=8.6, color='white'); a.text(T4.tot.mean() + 0.8, y, co(T4.tot.mean()) + ' s', va='center', fontweight='bold'); yt.append(y); yl.append('T4'); y += 1.4
for pl in ('Orin Nano', 'Xavier NX'):
    y0 = y
    for p in ('fp32', 'fp16', 'int8'):
        g = P[pl, p]; u, i = g.cpu.mean(), (g.est if pl[0] == 'O' else g.inf).mean(); a.barh(y, u, color=CPU, height=0.72, lw=0); a.barh(y, i, left=u, color=V if pl[0] == 'X' else 'white', edgecolor=V, height=0.72 if pl[0] == 'X' else 0.66, lw=0 if pl[0] == 'X' else 1, hatch=None if pl[0] == 'X' else '////')
        a.text(u / 2, y, co(u), ha='center', va='center', fontsize=8.6); a.text(u + i / 2, y, co(i), ha='center', va='center', fontsize=8.6, color='white' if pl[0] == 'X' else TINTA, bbox=None if pl[0] == 'X' else dict(fc='white', ec='none', pad=0.6)); a.text(u + i + 0.8, y, co(u + i) + ' s', va='center', fontweight='bold'); yt.append(y); yl.append(p.upper()); y += 1
    a.text(-0.205, y0 + 1, pl.replace(' ', '\n'), transform=a.get_yaxis_transform(), rotation=90, ha='center', va='center', fontweight='bold', linespacing=1.0); y += 0.4
a.set_yticks(yt); a.set_yticklabels(yl, color=TINTA); a.tick_params(axis='y', length=0); a.invert_yaxis(); a.set_xlim(0, 82); a.spines['left'].set_visible(False); a.set_xlabel("Media de los 32 pacientes de test (s)", labelpad=2)
fig.legend([plt.Rectangle((0, 0), 1, 1, facecolor=CPU, lw=0), plt.Rectangle((0, 0), 1, 1, facecolor=V, lw=0), plt.Rectangle((0, 0), 1, 1, facecolor='white', edgecolor=V, hatch='////', lw=0.8)], ["CPU", "Inferencia", "Inferencia estimada"], loc='center left', bbox_to_anchor=(0.10, 0.878), ncol=3, columnspacing=1.2, handlelength=1.1, handletextpad=0.4, borderpad=0, fontsize=8.6)
fig.text(0.655, 0.955, "(b) Inferencia respecto a la T4", fontweight='bold', va='center'); b = fig.add_axes([0.705, 0.165, 0.29, 0.665]); b.axhline(1, color=TINTA, lw=0.9, ls=(0, (4, 3))); r = np.random.RandomState(4); RZ = {}
for k, (pl, p) in enumerate((q, p) for q in ('Orin Nano', 'Xavier NX') for p in ('fp32', 'fp16', 'int8')):
    g = P[pl, p]; v = ((g.est if pl[0] == 'O' else g.inf) / T4.inf).values; RZ[pl, p] = v; x = k + (0.5 if k > 2 else 0); esp = np.array([q in ('A5C2D2', 'K5K6N1', 'E1L8Y4') for q in T4.index]); jx = x + (r.rand(32) - 0.5) * 0.4; b.scatter(jx[~esp], v[~esp], s=8, color=V, alpha=0.6, lw=0, zorder=3); b.scatter(jx[esp], v[esp], s=13, marker='D', facecolor='white', edgecolor='#B84A00', lw=0.9, zorder=3); b.plot([x - 0.3, x + 0.3], [np.median(v)] * 2, color=TINTA, lw=1.8, zorder=4); b.text(x, 15.2, co(np.median(v)), ha='center', va='bottom', fontsize=8.8)
b.set_xticks([0, 1, 2, 3.5, 4.5, 5.5]); b.set_xticklabels(['FP32', 'FP16', 'INT8'] * 2, fontsize=7.8, color=TINTA); b.tick_params(axis='x', length=0); b.set_xlim(-0.55, 6.05); b.set_yscale('log'); b.set_ylim(0.8, 21); b.set_yticks([1, 2, 5, 10]); b.set_yticklabels(['1', '2', '5', '10']); b.minorticks_off(); grid(b); b.set_ylabel("Inferencia, placa / T4", labelpad=2); b.text(1, -0.205, "Orin Nano (est.)", transform=b.get_xaxis_transform(), ha='center', fontsize=8.6); b.text(4.5, -0.205, "Xavier NX", transform=b.get_xaxis_transform(), ha='center', fontsize=8.6)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    fig.savefig(os.path.join(dest, 'fig_5_17_t4.png'), dpi=300); fig.savefig(os.path.join(dest, 'fig_5_17_t4.pdf'))
