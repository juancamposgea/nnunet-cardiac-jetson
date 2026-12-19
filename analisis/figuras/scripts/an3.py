import csv, statistics as st, random
from collections import defaultdict, Counter
from meta import *
import os as _o3
exec(open(_o3.path.join(_o3.path.dirname(_o3.path.abspath(__file__)),'an2.py')).read().split("ext={}")[0])   # carga V, med, FR, orin, xav, boot
def q(v,p):
    v=sorted(v); k=(len(v)-1)*p; f=int(k); c=min(f+1,len(v)-1); return v[f]+(v[c]-v[f])*(k-f)
X={ (r['fuente'],r['paciente']):r for r in rd('xavier_fe_completo.csv')}
fe_c={p:(1-min(c.values())/max(c.values()))*100 for p,c in V['colab'].items()}
d=[abs(fe_c[p]-float(X['Colab',p]['FE_pct'])) for p in fe_c]; print('colab curva vs fichero maxdiff %.3f'%max(d))
e=[fe_c[p]-med[p] for p in sorted(med)]; cat=lambda x: 0 if x<=40 else (1 if x<50 else 2)
print('colab n32: med %.2f q1 %.2f q3 %.2f medae %.2f mae %.2f bias %.2f ci %s same %d'%(st.median(e),q(e,.25),q(e,.75),st.median(map(abs,e)),st.mean(map(abs,e)),st.mean(e),boot(e),sum(cat(fe_c[p])==cat(med[p]) for p in med)))
miss=[p for p in med if not X['Colab',p]['FE_medico_pct']]; print('sin medico en fichero xavier:',miss,[T32[p] for p in miss])
for p in ('K5M7V5','B0H7V0'):
    print(p,'medico %.1f'%med[p],'orin',{k:orin[k][p] for k in orin},'xavier int8',xav[p],'colab %.1f'%fe_c[p],'xavier fp32',X['Xavier FP32',p]['FE_pct'][:5])
print('min FE por sistema: medico %.1f orin fp32 %.1f int8 %.1f xav int8 %.1f'%(min(med.values()),min(orin['fp32'].values()),min(orin['int8'].values()),min(xav.values())))
# FE en los instantes del experto (diagnostico) y sensibilidad +-1
for pr in ('colab','fp32','int8'):
    e_self=[];e_exp=[];d1=[];dmx=[];dmn=[];dsel=[]
    for p in sorted(med):
        c=V[pr][p]; n=len(c); td,ts=FR[p]
        fe_self=(1-min(c.values())/max(c.values()))*100
        fe_exp=(1-c[ts]/c[td])*100
        e_self.append(fe_self-med[p]); e_exp.append(fe_exp-med[p]); dsel.append(fe_self-fe_exp)
        im=max(c,key=c.get); imn=min(c,key=c.get)
        vmx=min(c[(im-1)%n],c[(im+1)%n]); vmn=max(c[(imn-1)%n],c[(imn+1)%n])     # peor sentido en ambos
        d1.append(fe_self-(1-vmn/vmx)*100); dmx.append((1-vmx/c[im])*100); dmn.append((vmn/c[imn]-1)*100)
        # un solo extremo desplazado (el mas favorable de los vecinos)
    print(pr,'| error FE propio: mae %.2f medae %.2f bias %.2f | en instantes del experto: mae %.2f medae %.2f bias %.2f | FE propio-FE en inst. experto: med %.2f mean %.2f max %.2f'%(st.mean(map(abs,e_self)),st.median(map(abs,e_self)),st.mean(e_self),st.mean(map(abs,e_exp)),st.median(map(abs,e_exp)),st.mean(e_exp),st.median(dsel),st.mean(dsel),max(dsel)))
    print('    +-1 instante peor caso en ambos extremos: dFE med %.2f max %.1f | dVmax med %.2f%% | dVmin med %.2f%%'%(st.median(d1),max(d1),st.median(dmx),st.median(dmn)))
# volumen del sistema en instantes del experto vs medico (ya en calidad csv) y volumen propio extremo vs medico
EXPV=defaultdict(dict)
for r in rd('orin_calidad_fp32.csv'): EXPV[r['paciente']][int(r['frame'])]=float(r['vol_VI_medico_ml'])
for pr in ('fp32','int8'):
    a=[];b=[]
    for p in med:
        td,ts=FR[p]; c=V[pr][p]
        a.append((max(c.values())/EXPV[p][td]-1)*100); b.append((min(c.values())/EXPV[p][ts]-1)*100)
    print(pr,'Vmax propio vs VTD medico: med %.1f%% | Vmin propio vs VTS medico: med %.1f%%'%(st.median(a),st.median(b)))
# Dice checks
R={k:rd(f'orin_calidad_{k}.csv') for k in ('fp32','fp16','int8')}; RX={k:rd(f'xavier_calidad_{k}.csv') for k in ('fp32','fp16','int8')}
for c in ('dice_VI','dice_MYO','dice_VD'):
    ms=[st.mean(float(r[c]) for r in T) for T in (R['fp32'],R['fp16'],RX['fp32'],RX['fp16'])]
    print(c,'medias fp32/16 orin, xavier',['%.5f'%m for m in ms],'rango %.5f'%(max(ms)-min(ms)))
    for nm,A,B in (('orin',R['fp16'],R['int8']),('xavier',RX['fp16'],RX['int8'])):
        dd=[float(b[c])-float(a[c]) for a,b in zip(A,B)]
        print('   ',nm,'d mean %.4f med %.4f ci %s min %.3f rel %.1f%% | negativos %d/64'%(st.mean(dd),st.median(dd),tuple(round(x,4) for x in boot(dd)),min(dd),st.mean(dd)/st.mean(float(a[c]) for a in A)*100,sum(x<0 for x in dd)))
allmin=min(float(b[c])-float(a[c]) for c in ('dice_VI','dice_MYO','dice_VD') for a,b in zip(R['fp16'],R['int8'])); print('min delta orin',allmin)
