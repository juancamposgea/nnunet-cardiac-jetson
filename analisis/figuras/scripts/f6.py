"""Separa el error de FE en error de segmentacion y eleccion del instante (Orin Nano; imprime tambien la Xavier NX).

FE en los instantes del experto: mascaras del sistema en los dos instantes anotados.
FE en los extremos propios: maximo y minimo que localiza el sistema (la que usa el articulo).
Es un analisis a posteriori: el sistema desplegado no conoce los instantes del experto.
Lee analisis/figuras/datos/ y escribe salida/fig_fe_instantes.pdf.
"""
from estilo import *
import csv, os as _os
from collections import defaultdict
D = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), 'datos') + '/'
def rd(f): return list(csv.DictReader(open(D+f)))
def fe(vtd,vts): return 100*(1-vts/vtd)
MOT={"Orin FP32":("orin_calidad_fp32.csv","A_fe_fp32.csv"),"Orin FP16":("orin_calidad_fp16.csv","A_fe_fp16.csv"),"Orin INT8":("orin_calidad_int8.csv","orin_fe_int8.csv"),
     "Xavier FP32":("xavier_calidad_fp32.csv","B_fe_fp32.csv"),"Xavier FP16":("xavier_calidad_fp16.csv","B_fe_fp16.csv"),"Xavier INT8":("xavier_calidad_int8.csv",None)}
EXP=defaultdict(dict)
for r in rd("orin_calidad_fp32.csv"): EXP[r['paciente']][int(r['frame'])]=float(r['vol_VI_medico_ml'])
P=sorted(EX for EX in EXP); TD={p:max(EXP[p],key=EXP[p].get) for p in P}; TS={p:min(EXP[p],key=EXP[p].get) for p in P}
REF={p:fe(EXP[p][TD[p]],EXP[p][TS[p]]) for p in P}
T={}
for k,(fv,ff) in MOT.items():
    v=defaultdict(dict)
    for r in rd(fv): v[r['paciente']][int(r['frame'])]=float(r['vol_VI_IA_ml'])
    if ff: a={r['paciente']:float(r['FE_IA_%']) for r in rd(ff)}
    else: a={r['paciente']:float(r['FE_pct']) for r in rd('xavier_fe_completo.csv') if 'INT8' in r['fuente'].upper()}
    seg=np.array([fe(v[p][TD[p]],v[p][TS[p]])-REF[p] for p in P]); tot=np.array([a[p]-REF[p] for p in P])
    T[k]=dict(seg=seg,tot=tot,ins=tot-seg,td=np.array([100*(v[p][TD[p]]/EXP[p][TD[p]]-1) for p in P]),ts=np.array([100*(v[p][TS[p]]/EXP[p][TS[p]]-1) for p in P]))
    print(k,'| instantes experto %+.1f | extremos propios %+.1f | eleccion %+.1f (>5 pp en %d) | TD %+.1f %% TS %+.1f %%'%(np.median(seg),np.median(tot),np.median(tot-seg),sum(tot-seg>5),np.median(T[k]['td']),np.median(T[k]['ts'])))
IDX=np.random.default_rng(42).integers(0,len(P),(20000,len(P)))
for pl in ("Orin","Xavier"):
    for c in ("tot","seg","ins"):
        x=T[pl+" INT8"][c]-T[pl+" FP32"][c]; lo,hi=np.percentile(np.median(x[IDX],axis=1),[2.5,97.5]); print(pl,'INT8-FP32',c,'%+.1f [%.1f, %.1f]'%(np.median(x),lo,hi))
# ---------- figura
fig,(ax,bx)=plt.subplots(1,2,figsize=(W2,3.0),gridspec_kw={"width_ratios":[1.25,1]})
YL=-24; jit=(np.random.RandomState(1).rand(len(P))-0.5)*0.24
def cajas(a,s,j):
    for x,(y,c) in s.items():
        a.boxplot([y],positions=[x],widths=0.44,patch_artist=True,showfliers=False,medianprops=dict(color=TINTA,linewidth=1.3),boxprops=dict(facecolor=c+"33",edgecolor=c,linewidth=0.9),whiskerprops=dict(color=c,linewidth=0.9),capprops=dict(color=c,linewidth=0.9))
        a.scatter(x+j,y,s=7,color=c,alpha=0.7,linewidths=0,zorder=3)
        a.text(x,1.02,f"{np.median(y):+.1f}".replace('-','\u2212'),transform=a.get_xaxis_transform(),ha="center",va="bottom",fontsize=9,color=TINTA)
A,B={},{}
for g,(k,c) in enumerate((("Orin FP32",C_FP32),("Orin INT8",C_INT8))):
    x0=g*2.3; A[x0]=(T[k]['seg'],c); A[x0+1]=(T[k]['tot'],c); B[x0]=(T[k]['td'],c); B[x0+1]=(T[k]['ts'],c)
    for i in range(len(P)): ax.plot([x0,x0+1],[T[k]['seg'][i],T[k]['tot'][i]],color="#9a9a9a",linewidth=0.45,alpha=0.7,zorder=2.2)
cajas(ax,A,0*jit); cajas(bx,B,jit); ax.set_ylim(YL,20.5)
i0=P.index("D1S5T8"); fuera=[p for i,p in enumerate(P) for k in ("Orin FP32","Orin INT8") for c in ("seg","tot") if not YL<T[k][c][i]<20.5]; print("fuera del eje:",fuera,round(T["Orin INT8"]['seg'][i0],1)); assert fuera==["D1S5T8"]
ax.plot(2.3,YL+0.9,marker="v",ms=5.5,mfc=C_INT8,mec="white",mew=0.6,zorder=5)
for a,l in ((ax,["Expert's\nframes","System's\nextrema"]),(bx,["ED","ES"])):
    a.axhline(0,color="#888888",linewidth=0.7); a.set_xlim(-0.55,3.85); a.set_xticks([0,1,2.3,3.3]); a.set_xticklabels(l*2,color=TINTA); grid(a)
    a.axvline(1.65,color="#cccccc",linewidth=0.6,linestyle=(0,(3,3)))
    for x,n in ((0.5,"FP32"),(2.8,"INT8")): a.text(x,1.10,n,transform=a.get_xaxis_transform(),ha="center",va="bottom",fontweight="bold",fontsize=9.5)
    a.text(-0.02,1.02,"Median",transform=a.transAxes,fontsize=9,color="#555555",style="italic",ha="right",va="bottom")
ax.set_ylabel("EF error (pp)"); bx.set_ylabel("Volume error in the\nexpert's frames (%)")
panel(ax,"a",x=-0.08,y=1.09); panel(bx,"b",x=-0.1,y=1.09)
fig.subplots_adjust(left=0.085,right=0.99,top=0.85,bottom=0.13,wspace=0.30)
save(fig,"fig_fe_instantes")
