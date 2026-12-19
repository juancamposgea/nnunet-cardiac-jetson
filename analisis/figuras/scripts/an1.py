import csv, random, statistics as st, json
from collections import defaultdict, Counter
from meta import *
import os as _os
_RAIZ = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
D = _os.path.join(_RAIZ, 'datos') + '/'
def rd(f): return list(csv.DictReader(open(D+f)))
def q(v,p):
    v=sorted(v); k=(len(v)-1)*p; f=int(k); c=min(f+1,len(v)-1); return v[f]+(v[c]-v[f])*(k-f)
def boot(v,n=20000,seed=1):
    r=random.Random(seed); m=[]; L=len(v)
    for _ in range(n): m.append(sum(v[r.randrange(L)] for _ in range(L))/L)
    m.sort(); return m[int(.025*n)], m[int(.975*n)]
# ---- FE
fe={}
for name,f in [('Orin FP32','A_fe_fp32.csv'),('Orin FP16','A_fe_fp16.csv'),('Orin INT8','orin_fe_int8.csv'),('B FP32','B_fe_fp32.csv'),('B FP16','B_fe_fp16.csv'),('Xavier INT8f','xavier_fe_int8.csv')]:
    R=rd(f); fe[name]={r['paciente']:(float(r['FE_medico_%']),float(r['FE_IA_%'])) for r in R}
X=rd('xavier_fe_completo.csv')
for r in X:
    
    if r['FE_pct'] and r['FE_medico_pct']: fe.setdefault(r['fuente'],{})[r['paciente']]=(float(r['FE_medico_pct']),float(r['FE_pct']))
def cat(x): return 0 if x<=40 else (1 if x<50 else 2)
res={}
for k,d in fe.items():
    if k=='Medico': continue
    e=[d[p][1]-d[p][0] for p in sorted(d)]
    ae=[abs(x) for x in e]
    lo,hi=boot(e)
    same=sum(cat(d[p][0])==cat(d[p][1]) for p in d)
    ct=Counter((cat(d[p][0]),cat(d[p][1])) for p in d)
    res[k]=dict(n=len(e),mean=st.mean(e),lo=lo,hi=hi,med=st.median(e),q1=q(e,.25),q3=q(e,.75),mae=st.mean(ae),medae=st.median(ae),maxae=max(ae),same=same,ct={f"{a}{b}":c for (a,b),c in sorted(ct.items())},FEm=st.mean(d[p][1] for p in d),
      le5=sum(a<=5 for a in ae), le10=sum(a<=10 for a in ae))
    print(k, {kk:(round(v,2) if isinstance(v,float) else v) for kk,v in res[k].items()})
med={p:fe['Medico'][p][0] for p in fe['Medico']}
print('medico cats',Counter(cat(v) for v in med.values()), 'mean',st.mean(med.values()), min(med.values()), max(med.values()))
json.dump(res,open(D+'fe_stats.json','w'),indent=1)
# vendor split
for k in ['Orin FP32','Orin INT8','Xavier INT8','Colab']:
    d=fe[k]
    for grp,vs in [('vistos AB','AB'),('no vistos CD','CD')]:
        e=[d[p][1]-d[p][0] for p in d if T32[p][0] in vs]
        print(k,grp,len(e),'bias %.2f mae %.2f med %.2f'%(st.mean(e),st.mean(map(abs,e)),st.median(e)))
# ---- Dice por fabricante
for f in ['orin_calidad_fp32.csv','orin_calidad_int8.csv','xavier_calidad_fp16.csv','xavier_calidad_int8.csv']:
    R=rd(f)
    for grp,vs in [('AB','AB'),('CD','CD'),('A','A'),('B','B'),('C','C'),('D','D')]:
        rr=[r for r in R if T32[r['paciente']][0] in vs]
        m=[st.mean(float(r[c]) for r in rr) for c in ('dice_VI','dice_MYO','dice_VD')]
        print(f,grp,len(rr),['%.4f'%x for x in m],'%.4f'%st.mean(m))
# ---- volumen ED/ES frente a medico (test)
for f in ['orin_calidad_fp32.csv','orin_calidad_int8.csv','xavier_calidad_fp32.csv','xavier_calidad_int8.csv']:
    R=rd(f); bp=defaultdict(list)
    for r in R: bp[r['paciente']].append((float(r['vol_VI_medico_ml']),float(r['vol_VI_IA_ml'])))
    ed=[];es=[];edm=[];esm=[]
    for p,v in bp.items():
        v.sort(); (ms,is_),(md,id_)=v[0],v[1]
        ed.append((id_-md)/md*100); es.append((is_-ms)/ms*100); edm.append(id_-md); esm.append(is_-ms)
    allv=ed+es
    print(f,'ED med %.1f%% mean %.1f%% (%.1f ml) | ES med %.1f%% mean %.1f%% (%.1f ml) | all med %.2f | ES peor que ED en %d/32'%(st.median(ed),st.mean(ed),st.mean(edm),st.median(es),st.mean(es),st.mean(esm),st.median(allv),sum(a<b for a,b in zip(es,ed))))
# ---- robustez instante
for f in ['robustez_instante_test32.csv','robustez_instante_timing20.csv']:
    R=rd(f)
    for pr in ['fp32','fp16','int8']:
        rr=[r for r in R if r['precision']==pr]
        a=[float(r['dFE_1instante_pp']) for r in rr]; b=[float(r['dFE_2instantes_pp']) for r in rr]
        vm=[float(r['dVol_max_1inst_%']) for r in rr]; vn=[float(r['dVol_min_1inst_%']) for r in rr]
        print(f,pr,len(rr),'dFE1 med %.2f max %.1f | dFE2 med %.2f | dVmax med %.2f | dVmin med %.2f'%(st.median(a),max(a),st.median(b),st.median(vm),st.median(vn)))
