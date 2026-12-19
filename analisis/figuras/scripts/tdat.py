import json, statistics as st
from collections import defaultdict
import os as _os
_RAIZ = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
D = _os.path.join(_RAIZ, 'datos') + '/'
PPS=json.load(open(D+'pps.json'))
def carga(f):
    o=json.load(open(D+f)); return o['mediciones']
def pac(m): return m.get('paciente') or m['case_id'].rsplit('_t',1)[0]
def por_paciente(med,coh):
    """dict[engine][pac] -> dict(pre,inf,rec,tot,nvol,npatch)"""
    d=defaultdict(lambda: defaultdict(lambda: dict(pre=0,inf=0,rec=0,tot=0,nvol=0,npatch=0,lec=0,esc=0)))
    for m in med:
        e=m.get('engine','colab'); p=pac(m); x=d[e][p]
        x['pre']+=m.get('t_preprocesado_s',0); x['inf']+=m.get('t_inferencia_s',0); x['rec']+=m.get('t_reconversion_s',0)
        x['lec']+=m.get('t_lectura_s',0); x['esc']+=m.get('t_escritura_s',0)
        x['tot']+=m['t_total_s']; x['nvol']+=1; x['npatch']+=m['n_slices']*PPS[coh][p]
    return d
def media(d,k): return st.mean(x[k] for x in d.values())
def volumenes(med,coh,eng):
    return [(m['n_slices']*PPS[coh][pac(m)], m['t_inferencia_s']) for m in med if m.get('engine','colab')==eng]
