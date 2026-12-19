from estilo import *
import sys; sys.path.insert(0,'.')
from nii import load
from scipy import ndimage as ndi
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import os as _os
# Imagenes y anotaciones de M&Ms (no incluidas: ver README) y mascaras predichas
N = _os.environ.get('MMS_NIFTI', 'nifti') + '/'
S = _os.environ.get('MASCARAS_XAVIER', 'mascaras_xavier') + '/segmentaciones_'
COL={1:"#e8323c",2:"#35b23c",3:"#3b62d9"}
def m(p): return np.rint(load(p)[0]).astype(int)
def img(p): return load(p)[0]
def win(a):
    lo,hi=np.percentile(a[a>0],[0.5,99.6]); return np.clip((a-lo)/(hi-lo),0,1)
def bbox(masks,z,pad):
    u=np.zeros_like(masks[0][:,:,z],bool)
    for M in masks: u|=M[:,:,z]>0
    xs,ys=np.where(u); cx,cy=(xs.min()+xs.max())/2,(ys.min()+ys.max())/2; h=max(xs.max()-xs.min(),ys.max()-ys.min())/2+pad
    return int(cx-h),int(cx+h),int(cy-h),int(cy+h)
UP=6
def sl2(a,z,bb,order=1):
    x0,x1,y0,y1=bb; s=a[x0:x1,y0:y1,z].T.astype(float)
    return ndi.zoom(s,UP,order=order)
def show(ax,I,z,bb):
    x0,x1,y0,y1=bb; c=I[x0:x1,y0:y1,z].T.astype(float)
    lo,hi=np.percentile(c,[0.5,99.7]); s=np.clip((c-lo)/(hi-lo),0,1)
    ax.imshow(s,cmap="gray",interpolation="lanczos",extent=(0,x1-x0,y1-y0,0),vmin=0,vmax=1)
def fill(ax,M,z,bb,alpha=0.5):
    x0,x1,y0,y1=bb
    for k,c in COL.items():
        f=ndi.gaussian_filter(sl2((M==k).astype(float),z,bb,1),1.2)
        if f.max()<0.5: continue
        yy,xx=np.mgrid[0:f.shape[0],0:f.shape[1]]
        ext=((xx+0.5)/UP-0.5, (yy+0.5)/UP-0.5)
        ax.contourf(ext[0],ext[1],f,levels=[0.5,2],colors=[c],alpha=alpha,antialiased=True)
        ax.contour(ext[0],ext[1],f,levels=[0.5],colors=[c],linewidths=0.6)
def line(ax,M,z,bb,c,lw,ls="-",k=1):
    f=ndi.gaussian_filter(sl2((M==k).astype(float),z,bb,1),1.2)
    if f.max()<0.5: return
    yy,xx=np.mgrid[0:f.shape[0],0:f.shape[1]]
    ax.contour((xx+0.5)/UP-0.5,(yy+0.5)/UP-0.5,f,levels=[0.5],colors=[c],linewidths=lw,linestyles=[ls])
def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
LEG=[Patch(fc=COL[1],alpha=.75,label="Cavidad del ventrículo izquierdo"),Patch(fc=COL[2],alpha=.75,label="Miocardio"),Patch(fc=COL[3],alpha=.75,label="Cavidad del ventrículo derecho")]

def fig_dataset():
    I=img(N+'img_C6E0F9_t00.nii.gz'); L=m(N+'lab_C6E0F9_t00.nii.gz'); z=5
    bb=bbox([L],z,38)
    fig,axes=plt.subplots(1,2,figsize=(W1*0.80,2.25))
    for ax,t in zip(axes,("Corte de eje corto, sin anotar","Anotación experta")):
        show(ax,I,z,bb); clean(ax); ax.set_title(t,pad=3)
    fill(axes[1],L,z,bb)
    fig.legend(handles=LEG,loc="lower center",ncol=3,handlelength=1.1,columnspacing=1.2,borderaxespad=0.1,fontsize=9)
    fig.subplots_adjust(left=0.005,right=0.995,top=0.92,bottom=0.10,wspace=0.03)
    fig.savefig(OUT+'fig_dataset.pdf',dpi=400); plt.close(fig); print('ok dataset')

def fig_paneles():
    I=img(N+'img_C4E9I1_t00.nii.gz'); z=5
    Ms=[m(N+'lab_C4E9I1_t00.nii.gz'),m(N+'colab_C4E9I1_t00.nii.gz'),m(N+'orin_fp32_C4E9I1_t00.nii.gz'),m(N+'orin_fp16_C4E9I1_t00.nii.gz'),m(N+'orin_int8_C4E9I1_t00.nii.gz')]
    tit=["Anotación experta","Predictor de referencia\n(PyTorch, T4)","FP32","FP16","INT8"]
    bb=bbox([Ms[0]],z,14)
    def dmean(L,P): return np.mean([2*((L==k)&(P==k)).sum()/((L==k).sum()+(P==k).sum()) for k in (1,2,3)])
    fig,axes=plt.subplots(1,5,figsize=(W2,2.05))
    for i,(ax,M,t) in enumerate(zip(axes,Ms,tit)):
        show(ax,I,z,bb); fill(ax,M,z,bb,0.5); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(True); s.set_color("#D55E00" if t=="INT8" else "#999999"); s.set_linewidth(1.4 if t=="INT8" else 0.5)
        ax.set_title(t,pad=4,fontsize=9,fontweight="bold",linespacing=1.15)
        ax.set_xlabel("" if i==0 else f"Dice medio {dmean(Ms[0],M):.3f}",fontsize=9,labelpad=3)
        if i: print(t.replace('\n',' '),round(dmean(Ms[0],M),3))
    fig.legend(handles=LEG,loc="lower center",ncol=3,handlelength=1.1,columnspacing=1.4,borderaxespad=0.1,fontsize=9)
    fig.subplots_adjust(left=0.005,right=0.995,top=0.84,bottom=0.19,wspace=0.04)
    fig.savefig(OUT+'fig_paneles.pdf',dpi=400); plt.close(fig); print('ok paneles')

def fig_cualitativa():
    casos=[("C6E0F9",0,8,5,"Caso representativo (C6E0F9)",20),("D1S5T8",23,14,5,"Caso difícil (D1S5T8)",30)]
    fig,axes=plt.subplots(2,2,figsize=(W1*0.80,W1*0.80*1.0))
    for r,(pid,td,ts,z,nom,pad) in enumerate(casos):
        Ls=[m(N+f'lab_{pid}_t{t:02d}.nii.gz') for t in (td,ts)]
        bb=bbox(Ls,z,pad)
        for c,(t,L) in enumerate(zip((td,ts),Ls)):
            ax=axes[r,c]; I=img(N+f'img_{pid}_t{t:02d}.nii.gz'); show(ax,I,z,bb); clean(ax)
            line(ax,L,z,bb,"#ffffff",1.7)
            line(ax,m(S+f'fp16/{pid}_t{t:02d}.nii.gz'),z,bb,C_FP16,1.2)
            line(ax,m(S+f'int8/{pid}_t{t:02d}.nii.gz'),z,bb,C_INT8,1.2,(0,(3,1.6)))
            if r==0: ax.set_title(("Telediástole","Telesístole")[c],pad=3,fontweight="bold")
            if c==0: ax.set_ylabel(nom,fontsize=9,labelpad=4)
    hs=[Line2D([],[],color="#888888",lw=2.2,label="Anotación experta (blanco)"),Line2D([],[],color=C_FP16,lw=1.4,label="FP16"),Line2D([],[],color=C_INT8,lw=1.4,ls=(0,(3,1.6)),label="INT8")]
    hs[0]=Line2D([],[],color="#000000",lw=2.2,label="Anotación experta")
    leg=fig.legend(handles=hs,loc="lower center",ncol=3,handlelength=2.2,columnspacing=1.6,borderaxespad=0.1)
    leg.get_lines()[0].set_color("#ffffff"); leg.get_lines()[0].set_path_effects([__import__('matplotlib.patheffects',fromlist=['x']).withStroke(linewidth=3.2,foreground="#555555")])
    fig.subplots_adjust(left=0.06,right=0.995,top=0.95,bottom=0.075,wspace=0.03,hspace=0.03)
    fig.savefig(OUT+'fig_cualitativa.pdf',dpi=400); plt.close(fig); print('ok cualitativa')
fig_dataset(); fig_paneles(); fig_cualitativa()
