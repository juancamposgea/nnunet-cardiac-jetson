"""Figuras 6 a 10 y A1: base, casos, bordes, variabilidad entre expertos, revision y curvas de entrenamiento. La 7 necesita NIFTI_CASOS."""
from estilo_articulo import *
from datos_articulo import *
import json, nibabel as nib, matplotlib.patheffects as pe
from matplotlib.patches import Rectangle
T, cT, vT, diT = cohorte('T'); C, cC, vC, diC = cohorte('C')
halo = lambda c, w=3: [pe.withStroke(linewidth=w, foreground=c)]

def fig_base():
    fig = plt.figure(figsize=(W2, 3.2)); a = fig.add_axes([.065, .235, .235, .62]); e = fig.add_axes([.325, .12, .325, .80]); q = fig.add_axes([.72, .235, .275, .62])
    for i, k in enumerate(('apex', 'medio', 'base')):
        for j, (c, r, m) in enumerate(((cT, True, 'o'), (cC, False, 's'))):
            P = dice_posicion(c); x = P[P.k == 'VI'][k].dropna().values; o = i * 2.1 + j * .85; caja(a, x, o, AZ, w=.6, m=m, relleno=r, ms=2.3 if r else 1.9, seed=i, alpha=.55)
            n0 = int((x == 0).sum())
            a.text(o, 1.035, str(n0), ha='center', va='bottom', fontsize=9, color=NAO, fontweight='bold')
    a.set(ylim=(-.04, 1.02), xlim=(-.6, 5.65), yticks=[0, .2, .4, .6, .8, 1], ylabel='Dice of the LV cavity'); a.set_xticks([.42, 2.52, 4.62]); a.set_xticklabels(['Apex', 'Middle', 'Base']); grid(a); a.text(2.52, 1.133, 'Frames with Dice 0', ha='center', va='bottom', fontsize=9, color=NAO)
    # esquema
    ROJ, VER, AUR = '#f2b8b5', '#9fd3a8', '#d9dfe6'
    def corazon(x0, v, an, pared, alto, nombre):
        y = np.linspace(0, v, 200); ex = an * (1 - ((v - y) / v) ** 2.4) ** (1 / 2.4); yi = np.linspace(pared, v, 200); ix = (an - pared) * (1 - ((v - yi) / (v - pared)) ** 2.4) ** (1 / 2.4); th = np.linspace(0, np.pi, 120)
        e.fill(x0 + 2.35 * np.cos(th), v + alto * np.sin(th), fc=AUR, ec='#8d99a6', lw=.8, zorder=1); e.fill(np.r_[x0 - ex, (x0 + ex)[::-1]], np.r_[y, y[::-1]], fc=VER, ec='#4c8f59', lw=.8, zorder=2); e.fill(np.r_[x0 - ix, (x0 + ix)[::-1]], np.r_[yi, yi[::-1]], fc=ROJ, ec='#b5564f', lw=.8, zorder=2.1)
        e.plot([x0 - an + pared, x0 + an - pared], [v, v], color=TI, lw=2, zorder=4, solid_capstyle='butt'); e.text(x0, -.7, nombre, ha='center', va='top', fontsize=9)
    corazon(0, 8.25, 3.0, .7, 2.0, 'End-diastole'); corazon(9.6, 6.75, 2.75, 1.05, 3.9, 'End-systole')
    for i in range(9):
        y = .9 + 1.1 * i; h = i == 6; e.plot([-3.7, 13.4], [y, y], color=NA if h else '#9a9a9a', lw=1.8 if h else .7, ls='-' if h else (0, (4, 3)), zorder=3)
    e.annotate('', (13.0, 6.65), (13.0, 8.25), arrowprops=dict(arrowstyle='-|>', color=TI, lw=1.1, mutation_scale=9, shrinkA=0, shrinkB=0), zorder=5)
    bb = dict(fc='white', ec='none', pad=.8)
    for x0, t in ((0, 'Ventricle'), (9.6, 'Atrium')): e.text(x0, 7.5, t, ha='center', va='center', fontsize=9, color=NAO, bbox=bb, zorder=6)
    e.text(4.85, 7.8, 'Same\nslice', ha='center', va='bottom', fontsize=9, color=NAO, path_effects=halo('white'), zorder=6, linespacing=1)
    for x0 in (0, 9.6): e.text(x0, 4.2, 'LV\ncavity', ha='center', va='center', fontsize=9, path_effects=halo(ROJ), zorder=6, linespacing=1)
    e.text(4.85, 11.1, 'Mitral valve', ha='center', va='bottom', fontsize=9)
    for p1, p0 in (((1.9, 8.35), (3.9, 11.05)), ((8.15, 6.85), (6.2, 11.05))): e.annotate('', p1, p0, arrowprops=dict(arrowstyle='-', color=GR, lw=.7), zorder=5)
    e.set(xlim=(-3.9, 13.6), ylim=(-1.9, 12.3)); e.axis('off')
    # correccion
    FT, _ = base_apex(T, cT); FC, _ = base_apex(C, cC)
    for j, (d, F, m, r) in enumerate(((T, FT, 'o', True), (C, FC, 's', False))):
        for i, x in enumerate((d.e_ie.abs(), F.e_b.abs(), F.e_a.abs())):
            o = i * 2.1 + j * .85; x = x.values.astype(float); g = x > 10
            q.boxplot([x], positions=[o], widths=.6, showfliers=False, whis=(0, 0), showcaps=False, patch_artist=True, boxprops=dict(fc=AZ + '26', ec=AZ, lw=.9), medianprops=dict(color=TI, lw=1.4), whiskerprops=dict(lw=0), zorder=2)
            z = np.random.default_rng(i + 3).uniform(-.2, .2, len(x))
            for k, cc in ((~g, AZ), (g, NA)): q.plot((o + z)[k], x[k], m, ms=2.4 if r else 2.1, mfc=cc if r else 'white', mec=cc, mew=0 if r else .6, alpha=.65 if cc == AZ else 1, zorder=3)
            q.text(o, 29, str(g.sum()), ha='center', va='bottom', fontsize=9, color=NAO, fontweight='bold')
    q.axhline(10, color=GR, lw=.7, ls=':', zorder=1); q.text(2.52, 31.75, 'Patients with more than 10 pp', ha='center', va='bottom', fontsize=9, color=NAO)
    q.set(xlim=(-.6, 5.65), ylim=(-.6, 28.6), yticks=range(0, 26, 5), ylabel='Absolute EF error (pp)'); q.set_xticks([.42, 2.52, 4.62]); q.set_xticklabels(['Not\ncorrected', "Expert's\nbase", "Expert's\napex"], linespacing=1.05); grid(q)
    fig.legend(handles=LEYC(), loc='lower center', ncol=2, borderaxespad=.05, handletextpad=.2, columnspacing=1.6, bbox_to_anchor=(.5, -.005))
    for x, l in ((.0, 'a'), (.325, 'b'), (.665, 'c')): fig.text(x + .005, .945, f'({l})', fontweight='bold', fontsize=9.5, va='center')
    save(fig, 'fig_base')

def fig_casos():
    EXP, MOD = '#FFD400', '#19D3FF'
    CASOS = [('E1L8Y4', 't24', 'TD', (1, 3, 5, 7, 9)), ('C8J7L5', 't07', 'TS', (1, 3, 5, 6, 7)), ('A9F3T5', 't24', 'TD', (10, 7, 5, 4, 3))]
    fig, axs = plt.subplots(3, 5, figsize=(W1, 4.1)); fig.subplots_adjust(left=.004, right=.996, top=.95, bottom=.12, wspace=.03, hspace=.19)
    for r, (p, t, f, ks) in enumerate(CASOS):
        lee = lambda q, tt=t: np.asanyarray(nib.load(f'{NII}{q}_{p}_{tt}.nii.gz').dataobj)
        I, G, P = lee('img'), np.rint(lee('exp')), np.rint(lee('mod')); z = nib.load(f'{NII}img_{p}_t24.nii.gz').header.get_zooms(); vv = float(np.prod(z[:3])) / 1000
        g = np.rint(lee('exp', 't24')); cx, cy = [int(v) for v in np.argwhere(g > 0).mean(0)[:2]]; R = int(round(62 / z[0])); w = (slice(cx - R, cx + R), slice(cy - R, cy + R))
        for j, (a, k) in enumerate(zip(axs[r], ks)):
            im = I[w + (k,)].T; a.imshow(im, cmap='gray', vmin=0, vmax=np.percentile(im, 99.3), interpolation='lanczos')
            for M, c in ((G, EXP), (P, MOD)):
                for m, lw, ls in ((M[w + (k,)] == 1, 1.3, '-'), (np.isin(M[w + (k,)], (1, 2)), .7, '-'), (M[w + (k,)] == 3, .8, (0, (3, 1.2)))):
                    if m.any(): a.contour(m.T.astype(float), [.5], colors=[c], linewidths=lw, linestyles=[ls])
            a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
            x, y = (G[..., k] == 1).sum() * vv, (P[..., k] == 1).sum() * vv; mal = (x == 0) != (y == 0)
            a.set_xlabel(f'{x:.1f} / {y:.1f}' if x and y else f"{x:.1f} / 0" if x else f'0 / {y:.1f}', fontsize=9, labelpad=2, color=NAO if mal else '#333333', fontweight='bold' if mal else 'normal')
            if r == 0: a.set_title(('Apex', '', '', '', 'Base')[j], fontsize=9.5, pad=3, fontweight='bold')
        print(p, f, 'experto %.1f modelo %.1f' % ((G == 1).sum() * vv, (P == 1).sum() * vv), 'cortes con VI experto', np.where((G == 1).any((0, 1)))[0], 'modelo', np.where((P == 1).any((0, 1)))[0])
        L = 20 / z[0]; a = axs[r, 0]; a.plot([4, 4 + L], [2 * R - 5] * 2, color='white', lw=2, solid_capstyle='butt', path_effects=[pe.withStroke(linewidth=3.6, foreground='black')])
    fig.legend(handles=[Line2D([], [], color='#d9b400', lw=2, label='Expert'), Line2D([], [], color='#10b5de', lw=2, label='Model'), Line2D([], [], color='#777777', lw=1.5, label='LV cavity'), Line2D([], [], color='#777777', lw=.8, label='Outer border'), Line2D([], [], color='#777777', lw=.9, ls=(0, (3, 1.2)), label='RV')],
               loc='lower center', ncol=5, bbox_to_anchor=(.5, -.005), handlelength=1.4, columnspacing=1.0, handletextpad=.4, borderaxespad=0)
    save(fig, 'fig_casos')

def fig_bordes():
    fig = plt.figure(figsize=(W2, 2.75)); a = fig.add_axes([.0, .15, .235, .74]); u = fig.add_axes([.315, .215, .28, .665]); v = fig.add_axes([.70, .165, .295, .715])
    BT, HT, ST, _ = bordes(T, cT); BC, HC, SC, _ = bordes(C, cC); EXPc = '#C99700'; m = HC.loc['TD'].median(); th = np.linspace(0, 2 * np.pi, 200); K = 5
    for r, col in ((m.ro + K * m.ext, AZ), (m.ri + K * m.int, AZ), (m.ro, EXPc), (m.ri, EXPc)): a.plot(r * np.cos(th), r * np.sin(th), color=col, lw=1.5)
    for r, dr in ((m.ro, K * m.ext), (m.ri, K * m.int)):
        for g in (45, 135, 225, 315): t_ = np.deg2rad(g); a.annotate('', ((r + dr) * np.cos(t_), (r + dr) * np.sin(t_)), (r * np.cos(t_), r * np.sin(t_)), arrowprops=dict(arrowstyle='-|>', color=TI, lw=.8, mutation_scale=6, shrinkA=0, shrinkB=0))
    a.text(0, 0, 'LV\ncavity', ha='center', va='center', fontsize=9, color=GR); a.set_aspect('equal'); a.axis('off'); L = m.ro + K * m.ext + .8; a.set(xlim=(-L, L), ylim=(-L, L))
    a.legend(handles=[Line2D([], [], color=EXPc, lw=1.8, label='Expert'), Line2D([], [], color=AZ, lw=1.8, label='Model')], loc='upper center', bbox_to_anchor=(.5, .0), ncol=2, handlelength=1.1, columnspacing=1, handletextpad=.4)
    xt = []
    for i, (k, f) in enumerate((('int', 'TD'), ('int', 'TS'), ('ext', 'TD'), ('ext', 'TS'))):
        for j, (H, d, r, mk) in enumerate(((HT, T, True, 'o'), (HC, C, False, 's'))): o = i * 2.0 + (.5 if i > 1 else 0) + j * .85; caja(u, H.loc[f][k].reindex(d.index).values, o, AZ, w=.6, m=mk, relleno=r, ms=2.3 if r else 1.9, seed=i, alpha=.55)
        xt.append(i * 2.0 + (.5 if i > 1 else 0) + .42)
    u.axhline(0, color=TI, lw=.8, zorder=1); u.set(ylim=(-4.4, 4.4), yticks=range(-4, 5, 2), ylabel='Displacement (mm)', xlim=(-.6, 7.95)); u.set_xticks(xt); u.set_xticklabels(['ED', 'ES', 'ED', 'ES']); u.yaxis.set_major_formatter(sg); grid(u)
    for x, l in (((xt[0] + xt[1]) / 2, 'Inner border'), ((xt[2] + xt[3]) / 2, 'Outer border')): u.text(x, -.13, l, transform=u.get_xaxis_transform(), ha='center', va='top', fontsize=9)
    n_f = [int((np.abs(H.loc[f][k].dropna()) > 4.4).sum()) for H in (HT, HC) for k in ('int', 'ext') for f in ('TD', 'TS')]; print('fuera de escala en desplazamiento', n_f)
    lab = ['Contour', 'Extent', 'Frame', 'Total']; yt = []
    for j, vol in enumerate(('VTD', 'VTS')):
        for i in range(4):
            y = -(j * 4.9 + i); yt.append(y)
            for S, dy, fc in ((ST, .19, AZ), (SC, -.19, 'white')): v.barh(y + dy, S[vol][i], height=.36, fc=fc, ec=AZ, lw=.8, zorder=2)
            lo = min(ST[vol][i], SC[vol][i], 0); hi = max(ST[vol][i], SC[vol][i], 0)
            t = f'{s1(ST[vol][i])} / {s1(SC[vol][i])}'; v.text(4.2, y, t, ha='left', va='center', fontsize=9, fontweight='bold' if i == 3 else 'normal')
    v.axvline(0, color=TI, lw=.8, zorder=3); v.set_yticks(yt); v.set_yticklabels(lab * 2); v.set(xlim=(-10.5, 13.5), xticks=[-10, -5, 0], ylim=(-8.6, .95)); v.set_xlabel('Mean difference (mL)', x=.42); v.xaxis.set_major_formatter(sg); grid(v, 'x')
    v.spines['bottom'].set_bounds(-10.5, 3.2)
    for y, l in ((.62, 'EDV'), (-4.28, 'ESV')): v.text(13.4, y + .25, l, ha='right', va='bottom', fontsize=9, fontweight='bold')
    fig.legend(handles=LEYC(), loc='upper center', ncol=2, borderaxespad=.05, handletextpad=.2, columnspacing=1.4, bbox_to_anchor=(.46, 1.0))
    for x, l in ((.0, 'a'), (.25, 'b'), (.61, 'c')): fig.text(x + .005, .945, f'({l})', fontweight='bold', fontsize=9.5, va='center')
    save(fig, 'fig_bordes')

def fig_interobs():
    def med(e):
        B = e[boot(len(e))]; return [(abs(e).mean(), ic(abs(B).mean(1))), (e.std(ddof=1), ic(B.std(1, ddof=1))), (np.sqrt((e ** 2).mean()), ic(np.sqrt((B ** 2).mean(1))))]
    M = {'T': med(T.e.values.astype(float)), 'C': med(C.e.values.astype(float))}; DI = {'T': diT.groupby(['clase', 'fase']).dice.mean(), 'C': diC.groupby(['clase', 'fase']).dice.mean()}
    for k in M: print(k, [(round(v, 2), i.round(2)) for v, i in M[k]], DI[k].round(3).to_dict())
    EXP = [('Mean absolute difference', '3 pairs, 50 participants [B]', [3.1, 3.0, 3.8]), ('Standard deviation of the difference', '3 pairs, 60 patients [C]', [4.5, 5.9, 5.8]), ('Root mean square error', '7 laboratories, 15 patients [S]', [4.6, 7.5])]
    AC = {('VI', 'TD'): (.956, .950), ('VI', 'TS'): (.898, .895), ('VD', 'TD'): (.930, .931), ('VD', 'TS'): (.866, .861), ('MIO', 'TD'): (.870, .868), ('MIO', 'TS'): (.891, .886)}; BA = '#cfcfcf'
    fig, (p, q) = plt.subplots(1, 2, figsize=(W2, 3.05), gridspec_kw=dict(width_ratios=[1, 1])); fig.subplots_adjust(left=.155, right=.995, top=.92, bottom=.27, wspace=.22)
    for j, (n, f, v) in enumerate(EXP):
        y = 2 - j; p.plot([min(v), max(v)], [y, y], color=BA, lw=10, solid_capstyle='butt', zorder=1)
        if len(v) == 3: p.plot(v, [y] * 3, '|', color=GR, ms=8, mew=1.3, zorder=2)
        for k, dy, m, fc in (('T', -.21, 'o', AZ), ('C', -.38, 's', 'white')): val, i = M[k][j]; p.plot(i, [y + dy] * 2, color=AZ, lw=1.1, zorder=2); p.plot(val, y + dy, m, ms=5, mfc=fc, mec=AZ, mew=1.1, zorder=3)
    p.set(xlim=(0, 8.4), ylim=(-.6, 2.3), yticks=[1.85, .85, -.15], xlabel='Disagreement in EF (pp)', xticks=range(0, 9, 2)); p.set_yticklabels(['Mean absolute\ndifference', 'Standard deviation\nof the difference', 'Root mean\nsquare error'], linespacing=1.1); p.tick_params(axis='y', length=0); p.spines['left'].set_visible(False); grid(p, 'x'); p.set_title('EF', pad=5, fontweight='bold'); q.set_title('Dice', pad=5, fontweight='bold')
    x = 0; tk = []
    for e in ('VI', 'VD', 'MIO'):
        for f in ('TD', 'TS'):
            mv = np.mean(AC[(e, f)]); q.plot([x - .3, x + .3], [mv, mv], color='#a9a9a9', lw=5, solid_capstyle='butt', zorder=1); q.plot(x - .12, DI['T'][(e, f)], 'o', ms=5, mfc=AZ, mec=AZ, zorder=3); q.plot(x + .12, DI['C'][(e, f)], 's', ms=4.8, mfc='white', mec=AZ, mew=1.1, zorder=3); tk.append(x); x += 1
        x += .5
    q.set(xticks=tk, ylim=(.80, .98), yticks=np.arange(.80, .981, .04), xlim=(-.6, x - .9), ylabel='Mean Dice'); q.set_xticklabels(['ED', 'ES'] * 3); grid(q); q.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.2f}'))
    for k, n in enumerate(('LV cavity', 'RV cavity', 'Myocardium')): q.text(k * 2.5 + .5, -.105, n, transform=q.get_xaxis_transform(), ha='center', va='top', fontsize=9)
    fig.legend(handles=[Line2D([], [], color=BA, lw=6, solid_capstyle='butt', label='Between experts (published)')] + [Line2D([], [], ls='', marker='o', ms=4.6, color=AZ, label='Model, test'), Line2D([], [], ls='', marker='s', ms=4.4, mfc='white', mec=AZ, mew=1.1, label='Model, screening')], loc='lower center', ncol=3, bbox_to_anchor=(.5, -.005), borderaxespad=0, columnspacing=1.8)
    panel(p, 'a', -.02, 1.02); panel(q, 'b', -.09, 1.02); save(fig, 'fig_interobs')

def fig_revision():
    fig, a = plt.subplots(figsize=(W1, 2.85)); fig.subplots_adjust(left=.105, right=.99, top=.87, bottom=.155)
    a.axvspan(45, 55, color='#e6e6e6', lw=0, zorder=0); a.axhline(0, color=GR, lw=.8, zorder=1)
    for y in (-10, 10): a.axhline(y, color=GR, lw=.7, ls=':', zorder=1)
    for d, m, r in ((C, 's', False), (T, 'o', True)):
        g = d.e.abs() > 10; f = (d.FE < 50) != (d.FEe < 50)
        for k, cc in ((~g, AZ), (g, NA)): a.plot(d.FE[k], d.e[k], m, ms=3.9 if r else 3.5, mfc=cc if r else 'white', mec=cc, mew=0 if r else .8, alpha=.9, zorder=3)
        a.plot(d.FE[f], d.e[f], 'o', ms=9.5, mfc='none', mec=TI, mew=1, zorder=4)
    a.set(xlim=(8, 83), ylim=(-22, 22), xticks=range(10, 81, 10), yticks=range(-20, 21, 10), xlabel='EF given by the model (%)', ylabel='Error against the expert (pp)'); a.yaxis.set_major_formatter(sg)
    fig.legend(handles=LEYC() + [Line2D([], [], ls='', marker='s', ms=5, color=NA, label='more than 10 pp'), Line2D([], [], ls='', marker='o', ms=8.5, mfc='none', mec=TI, label='other side of 50%')], loc='upper center', ncol=4, handletextpad=.2, columnspacing=1.1, borderaxespad=.05, bbox_to_anchor=(.54, 1.0))
    save(fig, 'fig_revision')

def fig_curvas():
    ep = {int(k): v for k, v in json.load(open(D + 'epocas.json')).items()}; E = np.arange(250); tl, vl, pdc = (np.array([ep[e][k] for e in E]) for k in ('tl', 'vl', 'pd')); val = json.load(open(D + 'summary_validacion_fold0.json'))['mean']
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.5)); fig.subplots_adjust(left=.085, right=.965, top=.84, bottom=.165, wspace=.25)
    a.plot(E, tl, color=AZ, lw=1, label='Training'); a.plot(E, vl, color='#E69F00', lw=1, label='Validation'); a.set(ylim=(-1.0, -.5), xlabel='Epoch', ylabel='Loss (Dice + CE)', xlim=(-3, 253)); grid(a); a.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=2, borderaxespad=0, columnspacing=1.2, handlelength=1.4, handletextpad=.4)
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f'−{abs(v):.1f}'))
    for k, n, c, ls in ((0, 'VI', '#0072B2', '-'), (2, 'VD', '#009E73', '-'), (1, 'Miocardio', '#CC79A7', '-')):
        b.plot(E, pdc[:, k], color=c, lw=.8, alpha=.85, ls=ls); b.plot(257, val[str(k + 1)]['Dice'], 'D', ms=4, color=c, clip_on=False, zorder=5)
    b.legend(handles=[Line2D([], [], color=c_, lw=1.4, label=n_) for n_, c_ in (('LV', '#0072B2'), ('RV', '#009E73'), ('Myocardium', '#CC79A7'))] + [Line2D([], [], ls='', marker='D', ms=4, color=GR, label='Final Dice')], loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=4, borderaxespad=0, columnspacing=1, handlelength=1.4, handletextpad=.4)
    b.set(ylim=(.83, .97), xlim=(-3, 253), xlabel='Epoch', ylabel='Validation pseudo-Dice', xticks=range(0, 251, 50), yticks=[.84, .88, .92, .96]); grid(b); panel(a, 'a', -.09, 1.02); panel(b, 'b', -.10, 1.02); save(fig, 'fig_curvas')
if __name__ == '__main__':
    fig_casos() if os.path.isdir(NII) else print('Figura 7: faltan los NIfTI (ver ../README.md)')
    fig_base(); fig_bordes(); fig_interobs(); fig_revision(); fig_curvas()
