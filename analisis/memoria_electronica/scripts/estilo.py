"""Estilo común de las figuras. La memoria usa la letra Caladea; si no está instalada, matplotlib avisa y usa otra."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import glob, numpy as np
for f in glob.glob('/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrepagella-*.otf'): fm.fontManager.addfont(f)
plt.rcParams.update({
 "font.family":"TeX Gyre Pagella","font.size":9,"axes.labelsize":9,"axes.titlesize":9.5,
 "xtick.labelsize":9,"ytick.labelsize":9,"legend.fontsize":9,
 "mathtext.fontset":"custom","mathtext.rm":"TeX Gyre Pagella","mathtext.it":"TeX Gyre Pagella:italic","mathtext.bf":"TeX Gyre Pagella:bold",
 "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#555555","axes.linewidth":0.6,
 "xtick.color":"#555555","ytick.color":"#555555","xtick.major.width":0.6,"ytick.major.width":0.6,
 "xtick.major.size":2.5,"ytick.major.size":2.5,"axes.labelcolor":"#1a1a1a","text.color":"#1a1a1a",
 "pdf.fonttype":42,"axes.unicode_minus":True,"legend.frameon":False,"hatch.linewidth":0.5,
 "savefig.dpi":200,
})
# Okabe-Ito
C_FP32,C_FP16,C_INT8="#0072B2","#E69F00","#D55E00"
C_REF,C_EXP="#7a7a7a","#111111"
C_ORIN,C_XAV,C_T4="#009E73","#CC79A7","#7a7a7a"
C_HOST,C_OVH,C_MOT="#b5b5b5","#56B4E9","#0072B2"
TINTA="#1a1a1a"; REJ="#e8e8e8"
PREC={"fp32":("FP32",C_FP32),"fp16":("FP16",C_FP16),"int8":("INT8",C_INT8)}
W1=5.31   # \textwidth MDPI (13.5 cm)
W2=7.09   # \fulllength   (18.0 cm)
import os as _os
_RAIZ = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
OUT = _os.path.join(_RAIZ, 'salida') + '/'
_os.makedirs(OUT, exist_ok=True)
def grid(ax,axis='y'):
    getattr(ax,axis+'axis').grid(True,color=REJ,linewidth=0.6); ax.set_axisbelow(True)
def panel(ax,letra,x=-0.02,y=1.04,**k):
    ax.text(x,y,f"({letra})",transform=ax.transAxes,fontweight="bold",fontsize=9.5,ha="right",va="bottom",**k)
def save(fig,name):
    fig.savefig(OUT+name+'.pdf'); plt.close(fig); print('ok',name)
def caja(ax,data,pos,color,w=0.5,pts=True,seed=0,ms=5,alpha=0.55):
    bp=ax.boxplot(data,positions=[pos],widths=w,patch_artist=True,showfliers=False,
        medianprops=dict(color=TINTA,linewidth=1.3),boxprops=dict(facecolor=color+"33",edgecolor=color,linewidth=0.9),
        whiskerprops=dict(color=color,linewidth=0.9),capprops=dict(color=color,linewidth=0.9))
    if pts:
        r=np.random.RandomState(seed); x=pos+(r.rand(len(data))-0.5)*w*0.55
        ax.scatter(x,data,s=ms,color=color,alpha=alpha,linewidths=0,zorder=3)
        return x
