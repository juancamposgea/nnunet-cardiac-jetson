import pandas as pd, numpy as np
# IC 95 % de la diferencia INT8 - FP16 (Tabla 6): bootstrap por instante y por paciente
import os
_R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'registros')
src={'Orin': os.path.join(_R, 'orin'), 'Xavier': os.path.join(_R, 'xavier', 'oct2026')}
B=20000
for pl,d in src.items():
    a=pd.read_csv(f'{d}/metricas_calidad_fp16.csv',dtype={'frame':str}); b=pd.read_csv(f'{d}/metricas_calidad_int8.csv',dtype={'frame':str})
    m=a.merge(b,on=['paciente','frame'],suffixes=('_f','_i'))
    pats=m.paciente.unique(); rng=np.random.default_rng(42)
    for c in ['VI','MYO','VD']:
        dd=(m[f'dice_{c}_i']-m[f'dice_{c}_f']).values
        # por instante
        rs=np.random.default_rng(42); idx=rs.integers(0,len(dd),(B,len(dd))); bi=dd[idx].mean(1)
        # por paciente
        g=[dd[(m.paciente==p).values] for p in pats]; rs=np.random.default_rng(42)
        ip=rs.integers(0,len(pats),(B,len(pats)))
        sums=np.array([x.sum() for x in g]); cnt=np.array([len(x) for x in g])
        bp=sums[ip].sum(1)/cnt[ip].sum(1)
        rel=dd.mean()/m[f'dice_{c}_f'].mean()*100
        print(pl,c,len(dd),len(pats),'med %.3f mean %.3f | inst [%.3f,%.3f] | pac [%.3f,%.3f] | rel %.1f%% | peor %d'%(np.median(dd),dd.mean(),*np.percentile(bi,[2.5,97.5]),*np.percentile(bp,[2.5,97.5]),rel,(dd<0).sum()))
