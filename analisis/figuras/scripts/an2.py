import csv, statistics as st, random
from collections import defaultdict, Counter
from meta import *
import os as _os
_RAIZ = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
D = _os.path.join(_RAIZ, 'datos') + '/'
def rd(f): return list(csv.DictReader(open(D+f)))
FR={'A5C2D2':(24,9),'A9F3T5':(24,8),'B0H7V0':(0,9),'C4E9I1':(0,8),'C5L0R0':(29,12),'C6E0F9':(0,8),'C8I7P7':(29,11),'C8J7L5':(24,7),'D1H6U2':(0,8),'D1R0Y5':(24,9),'D1S5T8':(23,14),'D2U0V0':(24,10),'D5G3W8':(23,8),'D6N7Q8':(24,9),'D7M8P9':(24,8),'D7T3V8':(24,7),'D8O0W2':(24,8),'E1L8Y4':(24,10),'E3F2U7':(0,7),'E4O8P3':(29,12),'G7Q2W0':(0,8),'H3R6S9':(24,9),'H6P7T1':(25,12),'I4L4V7':(22,9),'I7W4Y8':(27,10),'J6M5O2':(33,11),'K3R0Y7':(28,9),'K5K6N1':(24,9),'K5M7V5':(23,10),'K9N0W0':(29,12),'N2O7U5':(18,7),'O7Q7U3':(29,11)}
V=defaultdict(lambda: defaultdict(dict))
for r in csv.reader(open(D+'vol_test32.csv')):
    if r[0]=='precision': continue
    V[r[0]][r[1]][int(r[2])]=float(r[3])
med={r['paciente']:float(r['FE_medico_%']) for r in rd('A_fe_fp32.csv')}
orin={k:{r['paciente']:float(r['FE_IA_%']) for r in rd(f)} for k,f in [('fp32','A_fe_fp32.csv'),('fp16','A_fe_fp16.csv'),('int8','orin_fe_int8.csv')]}
xav={r['paciente']:float(r['FE_IA_%']) for r in rd('xavier_fe_int8.csv')}
def boot(v,n=20000,seed=1):
    r=random.Random(seed); m=[]; L=len(v)
    for _ in range(n): m.append(sum(v[r.randrange(L)] for _ in range(L))/L)
    m.sort(); return m[int(.025*n)], m[int(.975*n)]
ext={}
for pr in V:
    fe={};
    for p,c in V[pr].items():
        n=len(c); vmax=max(c.values()); vmin=min(c.values())
        fe[p]=(vmax-vmin)/vmax*100
        ext[pr,p]=(max(c,key=c.get),min(c,key=c.get),vmax,vmin,n)
    e=[fe[p]-med[p] for p in sorted(fe)]
    print(pr,'FE mean %.2f bias %.2f CI %s mae %.2f med %.2f'%(st.mean(fe.values()),st.mean(e),boot(e),st.mean(map(abs,e)),st.median(e)),
      'max|d| vs orin %.3f vs xavINT8 %.3f'%(max(abs(fe[p]-orin.get(pr,orin['fp32'])[p]) for p in fe), max(abs(fe[p]-xav[p]) for p in fe)))
    # coincidencias de instante (exacta y ciclica +-1)
    for tol in (0,1):
        def ok(a,b,n): d=abs(a-b); return min(d,n-d)<=tol
        td=sum(ok(ext[pr,p][0],FR[p][0],ext[pr,p][4]) for p in fe); ts=sum(ok(ext[pr,p][1],FR[p][1],ext[pr,p][4]) for p in fe)
        both=sum(ok(ext[pr,p][0],FR[p][0],ext[pr,p][4]) and ok(ext[pr,p][1],FR[p][1],ext[pr,p][4]) for p in fe)
        print('   tol',tol,'TD',td,'TS',ts,'ambos',both)
# perdida Vmax / Vmin de INT8 respecto a FP32 (cohorte de test, extremos que localiza cada sistema)
dmax=[(ext['int8',p][2]/ext['fp32',p][2]-1)*100 for p in med]; dmin=[(ext['int8',p][3]/ext['fp32',p][3]-1)*100 for p in med]
print('INT8 vs FP32 test: Vmax med %.1f mean %.1f | Vmin med %.1f mean %.1f | Vmin pierde mas en %d/32'%(st.median(dmax),st.mean(dmax),st.median(dmin),st.mean(dmin),sum(a<b for a,b in zip(dmin,dmax))))
# prediccion aritmetica dFE
pred=[];meas=[]
for p in med:
    a=ext['fp32',p]; b=ext['int8',p]
    meas.append((1-b[3]/b[2])*100-(1-a[3]/a[2])*100)
print('dFE INT8-FP32 mean %.2f med %.2f'%(st.mean(meas),st.median(meas)))
# volumen en instantes del medico: fp32 vs colab
T=defaultdict(lambda: defaultdict(dict))
for r in csv.reader(open(D+'curvas_volumen_VI.csv')):
    if r[0]=='conjunto': continue
    T[r[0],r[1]][r[2]][int(r[3])]=float(r[4])
for k in T: print(k,len(T[k]))
d=max(abs(T['test32','int8'][p][i]-V['int8'][p][i]) for p in med for i in V['int8'][p]); print('curvas vs vol_test32 int8 maxdiff',d)
# timing: perdida Vmax/Vmin INT8 vs FP16
a=T['timing20','fp16']; b=T['timing20','int8']
dmax=[(max(b[p].values())/max(a[p].values())-1)*100 for p in a]; dmin=[(min(b[p].values())/min(a[p].values())-1)*100 for p in a]
print('timing INT8 vs FP16: Vmax med %.1f | Vmin med %.1f | %d/20'%(st.median(dmax),st.median(dmin),sum(x<y for x,y in zip(dmin,dmax))))
