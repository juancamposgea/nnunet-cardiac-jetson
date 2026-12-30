"""Imprime todas las cifras propias que usa el articulo, para las dos cohortes."""
from datos_articulo import *
import sys
fm = lambda t, k=1: f'{t[0]:+.{k}f} [{t[1]:+.{k}f}; {t[2]:+.{k}f}]'
fa = lambda t, k=1: f'{t[0]:.{k}f} [{t[1]:.{k}f}; {t[2]:.{k}f}]'
fi = lambda t, k=1: f'({t[0]:+.{k}f} a {t[1]:+.{k}f})'
for q, nom in (('T', 'TEST 32'), ('C', 'CRIBADO 136')):
    d, c, v, di = cohorte(q); n = len(d); R = boot(n); print('\n' + '=' * 20, nom, '=' * 20)
    print('pacientes', n, '| volumenes', len(v), '| instantes por paciente', int(d.n.min()), '-', int(d.n.max()), '| anotados', 2 * n)
    print('fabricantes', d.fab.value_counts().to_dict(), '| sexo', d.sexo.value_counts().to_dict(), '| edad', Q(d.edad.astype(float)).round(1)); print('patologias', d.pat.value_counts().to_dict())
    print('FE experto: mediana', fa(Q(d.FEe)), 'min-max %.1f %.1f' % (d.FEe.min(), d.FEe.max()), '| categorias experto', np.bincount(cat(d.FEe)), '| VTDe', fa(Q(d.VTDe)), 'VTSe', fa(Q(d.VTSe)))
    print('\n-- DICE'); P = list(d.index)
    for k in ('VI', 'VD', 'MIO', 'media'):
        g = (di.groupby(['paciente', 'fase']).dice.mean() if k == 'media' else di[di.clase == k].set_index(['paciente', 'fase']).dice).unstack().reindex(P)
        for f, x in (('todos', g.values), ('TD', g[['TD']].values), ('TS', g[['TS']].values)):
            b = np.median(x[R].reshape(NB, -1), 1); print(f'{k:6s}{f:6s}', fa(Q(x.ravel()), 3), 'IC', ic(b).round(3), 'media %.3f' % x.mean(), 'min %.3f' % x.min())
        z = g.TS - g.TD; print('      TS-TD mediana %.3f' % z.median(), 'baja en', (z < 0).sum(), 'sube en', (z > 0).sum())
    print('por paciente', fa(Q(d.dice), 3), '| >=0.85:', (d.dice >= .85).sum(), '| <0.85 por fab', d[d.dice < .85].fab.value_counts().to_dict(), '| peores', d.dice.nsmallest(3).round(3).to_dict(), 'mejores', d.dice.nlargest(3).round(3).to_dict())
    print('\n-- FE y volumenes, extremos propios')
    def res(x, uni):
        a = np.abs(x); print(uni, 'signo', fm(Q(x)), 'IC', fi(ic(np.median(x[R], 1))), '| abs', fa(Q(a)), 'IC', ic(np.median(a[R], 1)).round(1), '| peor %+.1f' % x[a.argmax()], P[a.argmax()])
    e = d.e.values; res(e, 'FE pp'); print('   <=5', (abs(e) <= 5).sum(), '<=10', (abs(e) <= 10).sum(), '>10', d.index[abs(e) > 10].tolist(), '| e>0', (e > 0).sum())
    for k in ('VTD', 'VTS'): res(((d[k] / d[k + 'e'] - 1) * 100).values, k + ' %'); res((d[k] - d[k + 'e']).values, k + ' mL')
    print('signo opuesto eS vs eFE', ((np.sign(d.VTS / d.VTSe - 1) * np.sign(d.e)) < 0).sum())
    for k, ke in (('FE', 'FEe'), ('VTD', 'VTDe'), ('VTS', 'VTSe')):
        X, Y = d[ke].values.astype(float), d[k].values.astype(float); E = Y - X; A, B = X[R], Y[R]; A0, B0 = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True)
        sxy, sxx, syy = (A0 * B0).sum(1), (A0 ** 2).sum(1), (B0 ** 2).sum(1); pe, od = np.polyfit(X, Y, 1); sd = E.std(ddof=1)
        msr = 2 * ((X + Y) / 2).var(ddof=1); M = np.c_[X, Y]; g = M.mean(); msc = n * ((M.mean(0) - g) ** 2).sum(); mse = (((M - M.mean(1, keepdims=True) - M.mean(0) + g) ** 2).sum()) / (n - 1); icc = (msr - mse) / (msr + mse + 2 / n * (msc - mse))
        print(f'{k}: EAM {abs(E).mean():.2f}', ic(abs(E[R]).mean(1)).round(2), f'| r {np.corrcoef(X, Y)[0, 1]:.3f}', ic(sxy / np.sqrt(sxx * syy)).round(3), f'| pend {pe:.3f}', ic(sxy / sxx).round(3), f'ord {od:.2f} | sesgo {E.mean():+.2f}', ic(E[R].mean(1)).round(2), f'| DE {sd:.2f} RECM {np.sqrt((E**2).mean()):.2f} | limites {E.mean()-1.96*sd:+.1f} {E.mean()+1.96*sd:+.1f} dentro {(abs(E-E.mean())<=1.96*sd).sum()} | ICC(A,1) {icc:.3f}')
    E = d.e.values; B = E[R]; print('DE FE IC', ic(B.std(1, ddof=1)).round(2), 'RECM IC', ic(np.sqrt((B ** 2).mean(1))).round(2))
    print('matriz categorias\n', pd.crosstab(cat(d.FEe), cat(d.FE)).to_string(), '\n coinciden', (cat(d.FE) == cat(d.FEe)).sum(), '| con limite unico 50:', ((d.FE < 50) == (d.FEe < 50)).sum())
    for u, f in (('<50', lambda x: x < 50), ('<=40', lambda x: x <= 40)):
        ex, mo = f(d.FEe), f(d.FE); tp, fn, fp, tn = (ex & mo).sum(), (ex & ~mo).sum(), (~ex & mo).sum(), (~ex & ~mo).sum()
        print(u, 'experto', ex.sum(), 'modelo', mo.sum(), 'TP', tp, 'FN', d.index[ex & ~mo].tolist(), 'FP', d.index[~ex & mo].tolist(), 'sens %.1f (%.1f-%.1f)' % wilson(tp, tp + fn), 'esp %.1f (%.1f-%.1f)' % wilson(tn, tn + fp))
    print('\n-- INSTANTE'); 
    for m in (0, 1, 2): a, b = d.sD.abs() <= m, d.sS.abs() <= m; print('hasta', m, 'TD', a.sum(), 'TS', b.sum(), 'los dos', (a & b).sum())
    print('max dif TD', d.sD.abs().max(), 'TS', d.sS.abs().max(), '| efecto', fa(Q(d.efecto)), 'max %.1f' % d.efecto.max(), d.efecto.idxmax(), '| >5:', d.efecto[d.efecto > 5].sort_values().round(1).to_dict())
    s = (d.sD.abs() <= 1) & (d.sS.abs() <= 1); print('  si ninguno difiere >1 (n=%d): efecto' % s.sum(), fa(Q(d.efecto[s])), 'max %.1f' % d.efecto[s].max())
    x = d.e_ie.values; res(x, 'FE inst. experto'); print('   <=5', (abs(x) <= 5).sum(), '<=10', (abs(x) <= 10).sum(), 'categoria', (cat(d.FE_ie) == cat(d.FEe)).sum(), '| lim50', ((d.FE_ie < 50) == (d.FEe < 50)).sum(), '| peores', d.e_ie[d.e_ie.abs() > 10].sort_values().round(1).to_dict())
    print('\n-- FABRICANTE'); a, b = d[d.visto], d[~d.visto]; g = np.random.default_rng(SEM); IA, IB = g.integers(0, len(a), (NB, len(a))), g.integers(0, len(b), (NB, len(b)))
    for k, f in (('VI', lambda t: t.VI), ('VD', lambda t: t.VD), ('MIO', lambda t: t.MIO), ('dice', lambda t: t.dice), ('|e|', lambda t: t.e.abs())):
        x, y = f(a).values.astype(float), f(b).values.astype(float); print(f'{k:5s} vistos', fa(Q(x), 3), '| no vistos', fa(Q(y), 3), '| dif %.3f' % (np.median(y) - np.median(x)), ic(np.median(y[IB], 1) - np.median(x[IA], 1)).round(3))
    print('<=5:', (a.e.abs() <= 5).sum(), 'de', len(a), '|', (b.e.abs() <= 5).sum(), 'de', len(b), '| >10:', (a.e.abs() > 10).sum(), (b.e.abs() > 10).sum())
    print(d.groupby('fab').agg(n=('e', 'size'), dice=('dice', 'median'), abs_e=('e', lambda x: x.abs().median()), VI=('VI', 'mean'), MIO=('MIO', 'mean'), VD=('VD', 'mean'), dm=('dice', 'mean')).round(3).to_string())
    print('\n-- POSICION Y BASE'); T = dice_posicion(c)
    for k in ('VI', 'VD', 'MIO'): print(k, {p: (fa(Q(T[T.k == k][p]), 3), int((T[T.k == k][p] == 0).sum())) for p in ('apex', 'medio', 'base')})
    F, X = base_apex(d, c); vi = c[c.clase == 'VI']; ev = (vi.n_modelo + vi.n_experto - 2 * vi.n_comun) * vi.ml_voxel
    print('final distinto en', len(X), 'instantes de', X.p.nunique(), 'pacientes | omite', (X.cortes < 0).sum(), 'añade', (X.cortes > 0).sum(), '| TD', (X.fase == 'TD').sum(), 'TS', (X.fase == 'TS').sum(), '| por visto', X.visto.value_counts().to_dict(), 'de', 2 * int(d.visto.sum()), 2 * int((~d.visto).sum()))
    print('por fab', pd.crosstab(X.fab, np.sign(X.cortes)).to_dict(), '| mL de un corte: %.1f-%.1f' % (X[X.cortes.abs() == 1].ml.abs().min(), X[X.cortes.abs() == 1].ml.abs().max()), '| suma %.0f de %.0f mL (%.0f %%)' % (X.ml.abs().sum(), ev.sum(), 100 * X.ml.abs().sum() / ev.sum()))
    ap = vi.merge(vi[vi.n_experto > 0].groupby(['paciente', 'fase']).z.min().rename('ea').reset_index(), on=['paciente', 'fase']); print('error VI en el apex y mas alla: %.1f %%' % (100 * (((ap.n_modelo + ap.n_experto - 2 * ap.n_comun) * ap.ml_voxel)[ap.z <= ap.ea]).sum() / ev.sum()))
    print('misma base en los dos', F.misma_base.sum(), '| base distinta y |e|>10:', (~F.misma_base & (d.e.abs() > 10)).sum(), 'de', (d.e.abs() > 10).sum(), '| base distinta y |e|<=10', (~F.misma_base & (d.e.abs() <= 10)).sum(), 'de', (d.e.abs() <= 10).sum())
    for k, x in (('sin corregir', d.e_ie), ('base', F.e_b), ('apex', F.e_a)): a_ = x.abs(); print(f'{k:13s}', fa(Q(a_)), '<=5', (a_ <= 5).sum(), '>10', (a_ > 10).sum(), 'max %.1f' % a_.max(), 'IC mediana', ic(np.median(a_.values[R], 1)).round(1))
    dm = (F.e_b.abs() - d.e_ie.abs()); print('mejora', (dm < -1e-9).sum(), 'empeora', (dm > 1e-9).sum(), 'igual', (dm.abs() <= 1e-9).sum())
    print('\n-- BORDES'); b, H, S, t = bordes(d, c); print('cortes comunes', len(b))
    for f in ('TD', 'TS'):
        h = H.loc[f].reindex(P)
        for k in ('int', 'ext', 'pared'): x = h[k]; print(f, k, fm(Q(x), 2), 'IC', ic(np.median(x.values[R], 1)).round(2), '<0 en', (x < 0).sum(), '| vistos %.2f no vistos %.2f' % (x[d.visto].median(), x[~d.visto].median()))
        print('   pared rel. %', fa(Q(h.pared / h.g * 100)), '| miocardio %', fa(Q(t[f])), 'mayor en', (t[f] > 0).sum())
    for k in S: print(k, 'borde %+.2f extension %+.2f instante %+.2f total %+.2f mL' % S[k])
    print('\n-- REVISION'); z = d.FE.between(45, 55); f5 = (d.FE < 50) != (d.FEe < 50); g10 = d.e.abs() > 10
    print('zona 45-55:', z.sum(), '| otro lado', f5.sum(), 'en zona', (f5 & z).sum(), '| >10', g10.sum(), 'fuera', (g10 & ~z).sum(), '| e>0 en FEe<50: %d de %d; e<0 en FEe>70: %d de %d' % ((d.e[d.FEe < 50] > 0).sum(), (d.FEe < 50).sum(), (d.e[d.FEe > 70] < 0).sum(), (d.FEe > 70).sum()))
