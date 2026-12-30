"""Desglose del preprocesado por pasos y remuestreo corte a corte, en un ordenador (Sección 6.4 de la memoria de Electrónica).

Mide tres veces cada paso y se queda con el menor tiempo. En la memoria, 27 volúmenes: los 20 de calibración y siete de test, con
SciPy 1.15.3 y 1.10.1, las versiones de cada placa. Los resultados están en datos/sim_preprocesado.csv.
Uso: python3 sim_preprocesado.py SALIDA.json VOLUMEN.nii.gz [VOLUMEN.nii.gz ...]
"""

import glob, os, sys, time, json, numpy as np, scipy, nibabel as nib
from scipy.ndimage import zoom
FS=sys.argv[2:]; assert FS, __doc__
def prep(f):
    t=time.perf_counter; r={}
    a=t(); img=nib.load(f); d=img.get_fdata().astype(np.float32); r['leer']=t()-a; z=[float(x) for x in img.header.get_zooms()[:3]]; e=int(np.argmin(d.shape)); sp=[z[i] for i in range(3) if i!=e]
    if max(sp)>4: sp=sorted(z)[:2]
    fz=[s/1.25 for s in sp]; v=np.moveaxis(d,e,0)
    a=t(); A=zoom(v,[1.0]+fz,order=3,mode='nearest'); r['r3d']=t()-a
    a=t(); m,s=A.mean(),A.std(); N=(A-m)/(s+1e-8); r['norm']=t()-a
    a=t(); C=np.stack([zoom(c,fz,order=3,mode='nearest') for c in v]); r['r2d']=t()-a
    r['dif']=float(np.abs(A-C).max()/s); r['ig']=float((A==C).mean()); r['vout']=int(A.size); r['vin']=int(v.size); r['fz']=fz; return r
prep(FS[0]); out={}      # la primera pasada no se cuenta
for f in FS:
    R=[prep(f) for _ in range(3)]; b=dict(R[0])
    for k in('leer','r3d','norm','r2d'): b[k]=min(x[k] for x in R)
    out[os.path.basename(f)]=b
json.dump(dict(scipy=scipy.__version__,numpy=np.__version__,datos=out),open(sys.argv[1],'w'))
