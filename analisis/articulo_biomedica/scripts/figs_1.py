"""Figuras 1 a 5: metodo, Dice, concordancia, instante y fabricante. La 1 necesita NIFTI_CASOS."""
from estilo_articulo import *
from datos_articulo import *
from matplotlib.patches import FancyBboxPatch, Rectangle
import nibabel as nib
T, cT, vT, diT = cohorte('T'); C, cC, vC, diC = cohorte('C')

# ------------------------------------------------------------------ Figura 1
def fig_metodo():
    fig = plt.figure(figsize=(W2, 4.35)); u = fig.add_axes([0, .485, 1, .515]); u.set(xlim=(0, 100), ylim=(0, 32.6)); u.axis('off')
    def cj(x, y, an, al, tt, ls, ec, fc='white', col=TI):
        u.add_patch(FancyBboxPatch((x, y), an, al, boxstyle='round,pad=0,rounding_size=.7', fc=fc, ec=ec, lw=.9))
        n = len(ls); yy = y + al / 2 + (n) * 1.15
        u.text(x + an / 2, yy, tt, ha='center', va='center', fontweight='bold', fontsize=9, color=col)
        for i, l in enumerate(ls): u.text(x + an / 2, yy - 2.35 * (i + 1), l, ha='center', va='center', fontsize=9, color=col)
    u.text(3, 31.2, '(a)', fontweight='bold', fontsize=9.5, ha='left', va='center'); u.text(7, 31.2, 'Public version of M&Ms (345 studies)', fontsize=9, color=GR, va='center'); u.text(61, 31.2, 'Cohorts of this work', fontsize=9, color=GR, va='center')
    cj(3, 20.3, 33, 7.8, 'Training partition', ['150 annotated · Siemens and Philips'], '#777777')
    cj(3, 10.6, 33, 7.8, 'Validation partition', ['34 studies · four vendors'], '#777777')
    cj(3, .9, 33, 7.8, 'Test partition', ['136 studies · four vendors'], '#777777')
    cj(61, 24.6, 37.5, 4.2, '', [], '#777777', '#f2f2f2'); u.text(79.75, 26.7, 'Training: 120 patients, 240 volumes', ha='center', va='center', fontsize=9)
    cj(61, 19.4, 37.5, 4.2, '', [], '#777777', '#f2f2f2'); u.text(79.75, 21.5, 'Validation: 30 patients, 60 volumes', ha='center', va='center', fontsize=9)
    cj(61, 10.6, 37.5, 7.8, 'Test: 32 patients', ['848 volumes, 64 annotated'], AZ, '#d9e8f3')
    cj(61, .9, 37.5, 7.8, 'Screening: 136 patients', ['3756 volumes, 272 annotated'], AZ, 'white')
    fl = dict(arrowstyle='-|>', color=GR, lw=1, mutation_scale=9, shrinkA=0, shrinkB=0)
    u.annotate('', (60.6, 26.7), (36.4, 24.2), arrowprops=fl); u.annotate('', (60.6, 21.5), (36.4, 24.2), arrowprops=fl)
    u.annotate('', (60.6, 14.5), (36.4, 14.5), arrowprops=fl); u.annotate('', (60.6, 4.8), (36.4, 4.8), arrowprops=fl)
    for y, t in ((27.7, 'split by patient'), (15.9, '2 studies without images'), (6.2, 'all')): u.text(48.5, y, t, ha='center', va='center', fontsize=9, color=GR)
    # (b) cadena automatica, con un paciente real de test
    p = 'E1L8Y4'; Dn = NII
    fig.text(.03, .455, '(b)', fontweight='bold', fontsize=9.5, va='center'); fig.text(.07, .455, 'Automatic pipeline, without data from the expert', fontsize=9, color=GR, va='center')
    I = np.asanyarray(nib.load(f'{Dn}img_{p}_t24.nii.gz').dataobj); G = np.rint(np.asanyarray(nib.load(f'{Dn}mod_{p}_t24.nii.gz').dataobj)); z = nib.load(f'{Dn}img_{p}_t24.nii.gz').header.get_zooms()
    k = 5; cx, cy = [int(v) for v in np.argwhere(G > 0).mean(0)[:2]]; R_ = int(round(62 / z[0])); w = (slice(cx - R_, cx + R_), slice(cy - R_, cy + R_))
    im = I[w + (k,)].T; M = G[w + (k,)].T; vm = np.percentile(im, 99.3)
    h = .265; wx = h * 4.35 / W2; y0 = .115
    for j in (3, 2, 1, 0):   # pila de instantes
        a = fig.add_axes([.035 + .011 * j, y0 + .018 * j, wx, h]); a.imshow(im, cmap='gray', vmin=0, vmax=vm, interpolation='lanczos'); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(True); s.set_edgecolor('white'); s.set_linewidth(1.2)
    b = fig.add_axes([.315, y0, wx, h]); b.imshow(im, cmap='gray', vmin=0, vmax=vm, interpolation='lanczos'); b.set_xticks([]); b.set_yticks([])
    for v, c in ((1, '#e8323c'), (2, '#35b23c'), (3, '#3b62d9')):
        m = np.ma.masked_where(M != v, np.ones_like(M)); b.imshow(m, cmap=matplotlib.colors.ListedColormap([c]), alpha=.42, interpolation='nearest'); b.contour((M == v).astype(float), [.5], colors=[c], linewidths=.9)
    for s in b.spines.values(): s.set_visible(False)
    q = fig.add_axes([.575, y0 + .005, .225, h - .005]); V = vT[vT.paciente == p].sort_values('instante').vol_VI_ml.values; t = np.arange(len(V)); r = T.loc[p]
    q.plot(t, V, '-o', ms=2.2, lw=.9, color=AZ, mew=0); q.plot([r.td, r.ts], [r.VTD, r.VTS], 'o', ms=7, mfc='none', mec=AZ, mew=1.3)
    q.set(xlim=(-1, len(V)), ylim=(V.min() - 28, V.max() + 26), xticks=[0, 10, 20], yticks=[]); q.set_xlabel('Frame', labelpad=1); q.set_ylabel('LV volume', labelpad=2)
    q.text(r.td - .3 if r.td < 15 else r.td + .5, r.VTD + 8, 'EDV', ha='left' if r.td < 15 else 'right', va='bottom', fontsize=9, color=AZ); q.text(r.ts, r.VTS - 9, 'ESV', ha='center', va='top', fontsize=9, color=AZ)
    f = fig.add_axes([.835, y0 - .02, .16, h + .04]); f.axis('off'); f.set(xlim=(0, 1), ylim=(0, 1))
    f.add_patch(FancyBboxPatch((.02, .12), .96, .76, boxstyle='round,pad=0,rounding_size=.05', fc='#d9e8f3', ec=AZ, lw=.9)); f.text(.5, .62, r'EF = $\dfrac{\mathrm{EDV}-\mathrm{ESV}}{\mathrm{EDV}}$', ha='center', va='center', fontsize=9); f.text(.5, .3, f'{r.FE:.1f}%', ha='center', va='center', fontsize=10, fontweight='bold')
    for x, tx in ((.035 + wx / 2 + .012, 'All frames and\nslices of the study'), (.315 + wx / 2, '2D nnU-Net: LV,\nmyocardium and RV'), (.915, 'Ejection\nfraction')): fig.text(x, .072, tx, ha='center', va='top', fontsize=9, linespacing=1.1)
    for x0, x1 in ((.262, .303), (.492, .533), (.806, .833)): fig.add_artist(matplotlib.patches.FancyArrowPatch((x0, y0 + h / 2), (x1, y0 + h / 2), arrowstyle='-|>', mutation_scale=9, color=GR, lw=1, transform=fig.transFigure))
    save(fig, 'fig_metodo'); print(p, r.FE, r.FEe)

# ------------------------------------------------------------------ Figura 2
def fig_dice():
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.7), sharey=True); fig.subplots_adjust(left=.083, right=.995, top=.775, bottom=.10, wspace=.06)
    for a, k, n in zip(ax, ('VI', 'VD', 'MIO'), ('LV cavity', 'RV cavity', 'Myocardium')):
        for i, f in enumerate(('TD', 'TS')):
            for j, (di, r, m) in enumerate(((diT, True, 'o'), (diC, False, 's'))):
                x = di[(di.clase == k) & (di.fase == f)].dice.values; o = i * 2.1 + j * .82
                caja(a, x, o, AZ, w=.58, m=m, relleno=r, ms=2.4 if r else 2.1, seed=i, alpha=.6 if r else .55); a.text(o, 1.012, f'{np.median(x):.3f}', ha='center', va='bottom', fontsize=9)
                b = (x < .40).sum()
                if b: a.plot(o, .405, 'v', ms=4.5, color=NA, clip_on=False, zorder=5); print('fig_dice, fuera del eje:', k, f, round(x.min(), 2))
        a.set_xticks([.41, 2.51]); a.set_xticklabels(['End-diastole', 'End-systole']); a.set(xlim=(-.55, 3.47), ylim=(.40, 1.0)); a.set_title(n, pad=15, fontweight='bold'); grid(a); a.axvline(1.46, color='#cccccc', lw=.6, ls=(0, (3, 3)))
    ax[0].set_ylabel('Dice against the expert'); fig.legend(handles=LEYC(), loc='upper center', ncol=2, borderaxespad=.05, handletextpad=.2, columnspacing=1.6, bbox_to_anchor=(.53, 1.0)); margen(ax[0], 1.012)
    save(fig, 'fig_dice')

# ------------------------------------------------------------------ Figura 3
def fig_concordancia():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(W2, 2.85)); fig.subplots_adjust(left=.065, right=.995, top=.787, bottom=.155, wspace=.33)
    L = (0, 90)
    for u, v in ((0, 40), (40, 50), (50, 90)): a.fill_between([u, v], u, v, color='#eceff2', lw=0, zorder=0)
    a.plot(L, L, color=TI, lw=.8, zorder=1)
    for d, m, r in ((C, 's', False), (T, 'o', True)):
        mal = cat(d.FE) != cat(d.FEe)
        a.plot(d.FEe[~mal], d.FE[~mal], m, ms=3.2 if r else 2.8, mfc=AZ if r else 'white', mec=AZ, mew=0 if r else .6, alpha=.8, zorder=3 if r else 2)
        a.plot(d.FEe[mal], d.FE[mal], m, ms=3.8 if r else 3.4, mfc=NA if r else 'white', mec=NA, mew=0 if r else 1, zorder=4)
    a.set(xlim=L, ylim=L, xticks=[0, 20, 40, 50, 60, 80], yticks=[0, 20, 40, 50, 60, 80], xlabel='Expert EF (%)', ylabel='Model EF (%)'); a.set_aspect('equal')
    for ax, d, m, r, n in ((b, T, 'o', True, 'Test (32)'), (c, C, 's', False, 'Screening (136)')):
        x, y = (d.FE + d.FEe) / 2, d.e; s, sd = y.mean(), y.std(ddof=1); lo, hi = s - 1.96 * sd, s + 1.96 * sd; g = y.abs() > 10
        ax.axhspan(lo, hi, color='#eceff2', lw=0, zorder=0); ax.axhline(0, color=TI, lw=.7, zorder=1); ax.axhline(s, color=AZ, lw=1.1, ls=(0, (5, 2)), zorder=2)
        for k, cc in ((~g, AZ), (g, NA)): ax.plot(x[k], y[k], m, ms=3.2 if r else 2.8, mfc=cc if r else 'white', mec=cc, mew=0 if r else .7, alpha=.85, zorder=3)
        ax.set(xlim=(0, 90), ylim=(-22, 22), xticks=range(0, 81, 20), yticks=range(-20, 21, 10), xlabel='Mean of the two EFs (%)'); ax.yaxis.set_major_formatter(sg); 
        ax.set_title(n, pad=5, fontweight='bold'); print('fig_concordancia', n, 'sesgo', s1(s), 'limites', s1(lo), s1(hi))
    b.set_ylabel('Model EF − expert EF (pp)', labelpad=1)
    a.set_title('Both cohorts', pad=5, fontweight='bold')
    fig.legend(handles=LEYC() + [Line2D([], [], ls='', marker='s', ms=5, color=NA, label='Category change (a) or error of more than 10 pp (b, c)')], loc='upper center', ncol=3, handletextpad=.2, columnspacing=1.6, borderaxespad=.05, bbox_to_anchor=(.53, 1.0))
    panel(a, 'a', -.12, 1.03); panel(b, 'b', -.12, 1.03); panel(c, 'c', -.10, 1.03); save(fig, 'fig_concordancia')

# ------------------------------------------------------------------ Figura 4
def fig_instante():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(W2, 2.75), gridspec_kw=dict(width_ratios=[1.05, 1, 1.05])); fig.subplots_adjust(left=.065, right=.995, top=.75, bottom=.155, wspace=.33)
    k = np.arange(0, 5)
    for i, (d, fc, n) in enumerate(((T, AZ, 'Test'), (C, 'white', 'Screening'))):
        for j, s in enumerate(('sD', 'sS')):
            y = [100 * (d[s].abs() == q).mean() for q in k[:-1]] + [100 * (d[s].abs() >= 4).mean()]
            a.bar(k + j * 6 + (i - .5) * .4, y, .38, fc=fc, ec=AZ, lw=.8, label=n if j == 0 else None)
    a.set_xticks(list(k) + list(k + 6)); a.set_xticklabels(['0', '1', '2', '3', '≥4'] * 2); a.set(ylim=(0, 66), ylabel='Patients (%)', xlabel='Frame difference', yticks=[0, 20, 40, 60]); grid(a)
    for x, n in ((2, 'End-diastole'), (8, 'End-systole')): a.text(x, 1.035, n, transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=9.5, fontweight='bold')
    a.axvline(5, color='#cccccc', lw=.6, ls=(0, (3, 3)))
    for d, m, r in ((C, 's', False), (T, 'o', True)):
        x = np.maximum(d.sD.abs(), d.sS.abs()).astype(float); g = d.efecto > 5; j = np.random.default_rng(5).uniform(-.22, .22, len(d))
        for q, cc in ((~g, AZ), (g, NA)): b.plot((x + j)[q], d.efecto[q], m, ms=3.2 if r else 2.8, mfc=cc if r else 'white', mec=cc, mew=0 if r else .7, alpha=.85, zorder=3 if r else 2)
    b.axhline(5, color=GR, lw=.7, ls=':'); b.set(xlabel='Largest frame difference', ylabel='Increase in EF (pp)', xticks=range(7), yticks=range(0, 36, 5), ylim=(-1, 36.5)); grid(b); b.set_title('Effect on the EF', pad=5, fontweight='bold')
    p = 'D1S5T8'; V = vT[vT.paciente == p].sort_values('instante').vol_VI_ml.values; r = T.loc[p]
    c.plot(range(len(V)), V, '-o', ms=2.2, lw=.9, color=AZ, mew=0); c.plot([r.td, r.ts], [r.VTD, r.VTS], 'o', ms=7, mfc='none', mec=AZ, mew=1.3, label="Model's frame"); c.plot([r.tDe, r.tSe], [r.VTD_ie, r.VTS_ie], 's', ms=6.6, mfc='none', mec=NA, mew=1.3, label="Expert's frame")
    c.set(xlabel='Frame of the cycle', ylabel='LV volume (mL)', ylim=(62, 154), yticks=[80, 100, 120, 140]); c.set_xlim(-1, len(V)); grid(c); c.set_title('One test patient', pad=5, fontweight='bold')
    fig.legend(handles=LEYC() + [Line2D([], [], ls='', marker='s', ms=5, color=NA, label='Increase of more than 5 pp (b)')], loc='upper center', ncol=3, handletextpad=.2, columnspacing=1.6, borderaxespad=.05, bbox_to_anchor=(.53, 1.0))
    fig.legend(handles=c.get_legend_handles_labels()[0], loc='upper center', ncol=2, handletextpad=.2, columnspacing=1.6, borderaxespad=.05, bbox_to_anchor=(.53, .935), title=None)
    for x, l, dx in ((a, 'a', -.13), (b, 'b', -.14), (c, 'c', -.15)): panel(x, l, dx, 1.03)
    save(fig, 'fig_instante')

# ------------------------------------------------------------------ Figura 5
def fig_fabricante():
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.85)); fig.subplots_adjust(left=.08, right=.995, top=.775, bottom=.155, wspace=.19); F = ['Siemens', 'Philips', 'GE', 'Canon']
    for ax, f, (lo, hi), ytx, fmt in ((a, lambda d: d.dice, (.62, .97), .975, '{:.3f}'), (b, lambda d: d.e.abs(), (-.6, 20), 20.4, '{:.1f}')):
        for i, n in enumerate(F):
            cc = VI_ if i < 2 else NV_
            for j, (d, r, m) in enumerate(((T, True, 'o'), (C, False, 's'))):
                x = f(d)[d.fab == n].values.astype(float); o = i * 2.3 + j * .98; caja(ax, x, o, cc, w=.58, m=m, relleno=r, ms=2.6 if r else 2.4, seed=i + 7, alpha=.75); ax.text(o, ytx, fmt.format(np.median(x)), ha='center', va='bottom', fontsize=9)
        ax.set(ylim=(lo, hi), xlim=(-.6, 8.48)); ax.set_xticks([i * 2.3 + .49 for i in range(4)]); ax.set_xticklabels([f'{n}\n({(T.fab == n).sum()} and {(C.fab == n).sum()})' for n in F]); grid(ax); ax.axvline(3.94, color='#aaaaaa', lw=.7, ls=(0, (3, 3)))
        for x, t, cc in ((1.64, 'Seen in training', '#00664b'), (6.24, 'Unseen', '#8c3f6b')): ax.text(x, hi + (hi - lo) * .125, t, ha='center', va='bottom', fontsize=9.5, fontweight='bold', color=cc)
        margen(ax, ytx, x=-.02)
    a.set_ylabel('Mean Dice per patient'); b.set_ylabel('Absolute EF error (pp)'); b.axhline(10, color=GR, lw=.7, ls=':')
    fig.legend(handles=[Line2D([], [], ls='', marker='o', ms=4.4, color='#555555', label='Test'), Line2D([], [], ls='', marker='s', ms=4.2, mfc='white', mec='#555555', mew=.9, label='Screening')], loc='upper center', ncol=2, borderaxespad=.05, handletextpad=.2, columnspacing=1.4, bbox_to_anchor=(.53, 1.0))
    panel(a, 'a', -.09, 1.10); panel(b, 'b', -.07, 1.10); save(fig, 'fig_fabricante')
if __name__ == '__main__':
    fig_metodo() if os.path.isdir(NII) else print('Figura 1: faltan los NIfTI (ver ../README.md)')
    fig_dice(); fig_concordancia(); fig_instante(); fig_fabricante()
