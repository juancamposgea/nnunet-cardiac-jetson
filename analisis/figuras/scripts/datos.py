import json, csv, math, statistics as st
from collections import defaultdict
import os as _os
_RAIZ = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
D = _os.path.join(_RAIZ, 'datos') + '/'
def load_t(name):
    o=json.load(open(D+name)); return o['mediciones'], o.get('tiempos_carga_engine_s',{})
def by_patient(med):
    """dict[engine][paciente] -> lista de mediciones"""
    d=defaultdict(lambda: defaultdict(list))
    for m in med:
        pac=m.get('paciente') or m['case_id'].rsplit('_t',1)[0]
        d[m.get('engine','colab')][pac].append(m)
    return d
def linreg(x,y):
    n=len(x); mx=sum(x)/n; my=sum(y)/n
    sxx=sum((a-mx)**2 for a in x); sxy=sum((a-mx)*(b-my) for a,b in zip(x,y))
    b=sxy/sxx; a=my-b*mx
    ss_res=sum((yy-(a+b*xx))**2 for xx,yy in zip(x,y)); ss_tot=sum((yy-my)**2 for yy in y)
    return b,a,1-ss_res/ss_tot
def pearson(x,y):
    n=len(x); mx=sum(x)/n; my=sum(y)/n
    return sum((a-mx)*(b-my) for a,b in zip(x,y))/math.sqrt(sum((a-mx)**2 for a in x)*sum((b-my)**2 for b in y))
def pps_por_paciente(med_fp32, ms_parche):
    """parches por corte (1,2,4) inferidos del tiempo de inferencia FP32 por corte"""
    d=defaultdict(list)
    for m in med_fp32:
        pac=m['case_id'].rsplit('_t',1)[0]
        d[pac].append(m['t_inferencia_s']/m['n_slices']*1000/ms_parche)
    out={}
    for pac,v in d.items():
        r=st.median(v)
        out[pac]=min((1,2,4), key=lambda k: abs(math.log(r/k)))
    return out, {p: st.median(v) for p,v in d.items()}
