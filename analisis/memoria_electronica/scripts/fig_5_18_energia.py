"""Figuras 5.18 y 5.19 de la memoria de Electrónica: potencia, energía por estudio y trazas de las campañas de potencia.

Orin Nano: registros/orin (tegrastats_potencia.log, 6-10-2026). Xavier NX: campaña larga del 4-11-2026, en analisis/figuras/datos
(xavier_tegra_larga.log y xavier_ventanas_larga.json). Energía = potencia media de la ventana por tiempo medio de un estudio de la cohorte de tiempo.
Uso: python3 fig_5_18_energia.py [carpeta de salida] [carpeta del repositorio]
"""
import json, os, re, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
REPO = sys.argv[2] if len(sys.argv) > 2 else os.path.abspath(os.path.join(AQUI, '..', '..', '..'))
from estilo import *
import pandas as pd
plt.rcParams.update({"font.family": "Caladea", "font.size": 9}); co = lambda v, d=1: f"{v:.{d}f}".replace('.', ','); A = REPO + '/analisis/figuras/datos/'; R = REPO + '/registros/'
def tegra(f):
    r = []
    for l in open(f):
        m = re.match(r'(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d)', l); p = re.search(r'VDD_IN (\d+)mW', l); g = re.search(r'gpu@([\d.]+)C', l, re.I); q = re.search(r'VDD_CPU_GPU_CV (\d+)mW', l); s = re.search(r'VDD_SOC (\d+)mW', l); u = re.search(r'GR3D_FREQ (\d+)%', l)
        if m and p: r.append((m[1], int(p[1]) / 1000, float(g[1]) if g else np.nan, int(q[1]) / 1000 if q else np.nan, int(s[1]) / 1000 if s else np.nan, int(u[1])))
    d = pd.DataFrame(r, columns=['t', 'P', 'T', 'cgc', 'soc', 'gpu']); d['t'] = pd.to_datetime(d.t, format='%m-%d-%Y %H:%M:%S'); return d
def ventanas(f): return {v['etiqueta']: (pd.to_datetime(v['inicio'], format='%m-%d-%Y %H:%M:%S'), pd.to_datetime(v['fin'], format='%m-%d-%Y %H:%M:%S'), v.get('n_volumenes'), v.get('duracion_s')) for v in json.load(open(f))}
CAM = {'Orin Nano': (tegra(R + 'orin/tegrastats_potencia.log'), ventanas(R + 'orin/ventanas_potencia.json')), 'Xavier NX': (tegra(A + 'xavier_tegra_larga.log'), ventanas(A + 'xavier_ventanas_larga.json'))}; EXTRA = {'Xavier corta': (tegra(A + 'xavier_tegra_corta.log'), ventanas(A + 'xavier_ventanas_corta.json'))}
def resumen(d, v):
    o = {}
    for k, (i, f, n, s) in v.items(): q = d[(d.t >= i) & (d.t < f)]; o[k] = dict(P=q.P.mean(), Pmax=q.P.max(), T=q['T'].mean(), Tmax=q['T'].max(), cgc=q.cgc.mean(), soc=q.soc.mean(), gpu=q.gpu.mean(), n=len(q), vol=n, dur=s, T0=q['T'].iloc[:20].mean(), T1=q['T'].iloc[-20:].mean())
    return pd.DataFrame(o).T.astype(float)
def tiempos(d): m = pd.DataFrame(json.load(open(R + d + '/resultados_tiempos_timing_20.json'))['mediciones']); m['pac'] = m.case_id.str[:6]; return m.groupby(['engine', 'pac']).t_total_s.sum().groupby('engine').mean()
S = {k: resumen(*c) for k, c in CAM.items()}; TT = {'Orin Nano': tiempos('orin'), 'Xavier NX': tiempos('xavier/oct2026')}; PR = ('fp32', 'fp16', 'int8')
for k in S: S[k]['E'] = [np.nan if p == 'reposo' else S[k].P[p] * TT[k][p] for p in S[k].index]; S[k]['Enet'] = [np.nan if p == 'reposo' else (S[k].P[p] - S[k].P['reposo']) * TT[k][p] for p in S[k].index]
CP = {'fp32': '#5A6B7B', 'fp16': '#D98E00', 'int8': '#B84A00'}; CR = '#C9C9C9'
f1 = plt.figure(figsize=(6.3, 2.35))
for i, (tit, uni) in enumerate((("(a) Potencia media", "Potencia (W)"), ("(b) Energía por estudio", "Energía (J)"))):
    a = f1.add_axes([0.082 + i * 0.51, 0.205, 0.405, 0.67]); f1.text(0.005 + i * 0.505, 0.945, tit, fontweight='bold', va='center')
    for j, pl in enumerate(S):
        rep = S[pl].P['reposo']
        for k, p in enumerate(PR):
            x = j * 3.7 + k; v = S[pl].P[p] if i == 0 else S[pl].E[p]; base = rep if i == 0 else S[pl].E[p] - S[pl].Enet[p]
            a.bar(x, base, width=0.74, color=CR, lw=0); a.bar(x, v - base, bottom=base, width=0.74, color=CP[p], lw=0); a.text(x, v + (0.2 if i == 0 else 18), co(v) if i == 0 else f"{v:.0f}", ha='center', va='bottom', fontweight='bold')
        a.text(j * 3.7 + 1, -0.225, pl, transform=a.get_xaxis_transform(), ha='center', fontsize=9)
    a.set_xticks([0, 1, 2, 3.7, 4.7, 5.7]); a.set_xticklabels(['FP32', 'FP16', 'INT8'] * 2, color=TINTA); a.tick_params(axis='x', length=0); a.set_xlim(-0.6, 6.3); a.set_ylim(0, 12.8 if i == 0 else 1150); a.set_yticks([0, 4, 8, 12] if i == 0 else [0, 250, 500, 750, 1000]); grid(a); a.set_ylabel(uni, labelpad=2)
f1.legend([plt.Rectangle((0, 0), 1, 1, facecolor=CR, lw=0)], ["Consumo en reposo"], loc='center right', bbox_to_anchor=(0.998, 0.945), handlelength=1, handletextpad=0.4, borderpad=0)
f2 = plt.figure(figsize=(6.3, 3.0))
for i, (pl, (d, v)) in enumerate(CAM.items()):
    t0 = v['reposo'][0]; m = lambda t: (t - t0).total_seconds() / 60; x = (d.t - t0).dt.total_seconds() / 60; s = (x > -0.4) & (x < m(v['int8'][1]) + 0.4); X0, W = 0.075 + i * 0.5, 0.42; f2.text(X0 - 0.07, 0.965, f"({'ab'[i]}) {pl}", fontweight='bold', va='center')
    a = f2.add_axes([X0, 0.50, W, 0.375]); b = f2.add_axes([X0, 0.135, W, 0.285]); n = 21 if i == 0 else 121
    a.plot(x[s], d.P[s], color='#BFD5E6', lw=0.5, zorder=2); a.plot(x[s], d.P.rolling(n, center=True, min_periods=1).mean()[s], color='#0B3C5D', lw=1.2, zorder=3); b.plot(x[s], d['T'][s], color='#A2467A', lw=1, zorder=3)
    for k, (u, w, *_) in v.items():
        for q in (a, b): q.axvspan(m(u), m(w), color=CR if k == 'reposo' else CP[k], alpha=0.35 if k == 'reposo' else 0.16, lw=0, zorder=0)
        if k != 'reposo': a.text((m(u) + m(w)) / 2, 1.03, k.upper(), transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=8.6)
    for q in (a, b): q.set_xlim(-0.4 if i == 0 else -1.5, m(v['int8'][1]) + (0.2 if i == 0 else 1)); grid(q)
    a.set_ylim(4, 20); a.set_yticks([5, 10, 15, 20]); a.set_xticklabels([]); b.set_ylim(40, 62); b.set_yticks([40, 50, 60]); b.set_xlabel("Minutos desde el inicio", labelpad=2); q = [0, 2, 4, 6, 8] if i == 0 else [0, 20, 40, 60]; a.set_xticks(q); b.set_xticks(q)
    if i == 0: a.set_ylabel("Potencia (W)", labelpad=2); b.set_ylabel("GPU (°C)", labelpad=2)
if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else OUT
    for h, n in ((f1, 'fig_5_18_energia'), (f2, 'fig_5_19_trazas')): h.savefig(os.path.join(dest, n + '.png'), dpi=300); h.savefig(os.path.join(dest, n + '.pdf'))
