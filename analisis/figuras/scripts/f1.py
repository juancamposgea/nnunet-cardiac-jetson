from estilo import *
import csv, json, statistics as st
from collections import defaultdict
from meta import *
import os as _os
_RAIZ = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
D = _os.path.join(_RAIZ, 'datos') + '/'
def rd(f): return list(csv.DictReader(open(D+f)))

# ---------- fig_cohortes
def fig_cohortes():
    filas=[("Training + validation\n(150 studies)",[75,75,0,0]),
           ("Test (32 patients)",[4,10,10,8]),
           ("Timing and power (20)",[2,3,5,10])]
    cols=["#0072B2","#56B4E9","#E69F00","#D55E00"]; noms=["Siemens (A)","Philips (B)","GE (C)","Canon (D)"]
    fig,ax=plt.subplots(figsize=(W1,1.55))
    for i,(lab,v) in enumerate(filas):
        tot=sum(v); x=0
        for k,n in enumerate(v):
            if n==0: continue
            w=n/tot*100
            ax.barh(i,w,left=x,height=0.62,color=cols[k],edgecolor="white",linewidth=1.2,hatch="////" if k>=2 else "",label=noms[k] if i==1 else None)
            ax.text(x+w/2,i,str(n),ha="center",va="center",fontsize=9,color="white" if k==0 else TINTA,fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.18",fc="white",ec="none") if k>=2 else None)
            x+=w
    ax.set_yticks(range(3)); ax.set_yticklabels([f[0] for f in filas],color=TINTA); ax.invert_yaxis()
    ax.set_xlim(0,100); ax.set_xlabel("Studies by vendor (%)"); grid(ax,'x')
    h,l=ax.get_legend_handles_labels()
    fig.legend(h,l,loc="upper center",ncol=4,handlelength=1.4,columnspacing=1.4,borderaxespad=0.1)
    fig.subplots_adjust(left=0.30,right=0.985,top=0.86,bottom=0.27)
    save(fig,"fig_cohortes")

# ---------- fig_dice_cajas
def fig_dice():
    cfg=[("FP32",C_FP32,rd('orin_calidad_fp32.csv')),("FP16",C_FP16,rd('orin_calidad_fp16.csv')),
         ("INT8\nOrin",C_INT8,rd('orin_calidad_int8.csv')),("INT8\nXavier",C_INT8,rd('xavier_calidad_int8.csv'))]
    fig,axes=plt.subplots(1,3,figsize=(W2,2.65),sharey=True)
    for ax,(col,tit) in zip(axes,[("dice_VI","Left ventricle"),("dice_MYO","Myocardium"),("dice_VD","Right ventricle")]):
        for i,(lab,c,R) in enumerate(cfg):
            v=[float(r[col]) for r in R]; assert min(v)>0.42,min(v)
            caja(ax,v,i,c,w=0.56,seed=i,ms=3.5,alpha=0.45)
            ax.text(i,1.02,f"{st.median(v):.3f}",transform=ax.get_xaxis_transform(),ha="center",va="bottom",fontsize=9,color=TINTA)
        ax.set_xticks(range(4)); ax.set_xticklabels([c[0] for c in cfg],color=TINTA)
        ax.set_title(tit,pad=19,fontweight="bold"); grid(ax); ax.set_ylim(0.42,1.0); ax.set_xlim(-0.55,3.55)
        ax.axvline(1.5,color="#cccccc",linewidth=0.6,linestyle=(0,(3,3)))
    axes[0].set_ylabel("Dice against the expert")
    axes[0].text(-0.035,1.02,"Median",transform=axes[0].transAxes,fontsize=9,color="#555555",style="italic",ha="right",va="bottom")
    fig.subplots_adjust(left=0.085,right=0.995,top=0.84,bottom=0.135,wspace=0.06)
    save(fig,"fig_dice_cajas")

# ---------- fig_cajas_fe
def fe(f): return {r['paciente']:float(r['FE_IA_%'])-float(r['FE_medico_%']) for r in rd(f)}
def fig_cajas_fe():
    S=[("Orin Nano",[fe('A_fe_fp32.csv'),fe('A_fe_fp16.csv'),fe('orin_fe_int8.csv')]),
       ("Xavier NX",[fe('B_fe_fp32.csv'),fe('B_fe_fp16.csv'),fe('xavier_fe_int8.csv')])]
    fig,axes=plt.subplots(1,2,figsize=(W1,2.85),sharey=True)
    for ax,(nom,ds) in zip(axes,S):
        pac=sorted(ds[0]); assert all(-17<d[p]<21.5 for d in ds for p in pac)
        ax.axhspan(-5,5,color="#000000",alpha=0.05,linewidth=0,zorder=0); ax.axhline(0,color="#888888",linewidth=0.7)
        for p in pac: ax.plot(range(3),[d[p] for d in ds],color="#9a9a9a",linewidth=0.45,alpha=0.6,zorder=2.2)
        for i,(d,(k,(lab,c))) in enumerate(zip(ds,PREC.items())):
            v=[d[p] for p in pac]; caja(ax,v,i,c,w=0.42,pts=False)
            ax.scatter([i]*len(v),v,s=7,color=c,alpha=0.75,linewidths=0,zorder=3)
            ax.text(i,1.02,f"{st.median(v):+.1f}",transform=ax.get_xaxis_transform(),ha="center",va="bottom",fontsize=9,color=TINTA)
        ax.set_xticks(range(3)); ax.set_xticklabels(["FP32","FP16","INT8"],color=TINTA)
        ax.set_title(nom,pad=19,fontweight="bold"); grid(ax); ax.set_ylim(-17,21.5); ax.set_xlim(-0.45,2.45)
    axes[0].set_ylabel("EF error, AI − expert (pp)")
    axes[0].text(-0.035,1.02,"Median",transform=axes[0].transAxes,fontsize=9,color="#555555",style="italic",ha="right",va="bottom")
    fig.subplots_adjust(left=0.115,right=0.99,top=0.86,bottom=0.085,wspace=0.06)
    save(fig,"fig_cajas_fe")

# ---------- fig_categorias
def fig_categorias():
    med={r['paciente']:float(r['FE_medico_%']) for r in rd('A_fe_fp32.csv')}
    def ia(f): return {r['paciente']:float(r['FE_IA_%']) for r in rd(f)}
    cat=lambda x: 0 if x<=40 else (1 if x<50 else 2)
    S=[("FP32 and FP16 (both boards)",ia('A_fe_fp32.csv'),C_FP32),("INT8, Orin Nano",ia('orin_fe_int8.csv'),C_INT8),("INT8, Xavier NX",ia('xavier_fe_int8.csv'),C_INT8)]
    names=["≤40%","41–49%","≥50%"]
    fig,axes=plt.subplots(1,3,figsize=(W1,2.2),sharey=True)
    for ax,(tit,d,c) in zip(axes,S):
        M=np.zeros((3,3),int)
        for p in med: M[cat(med[p]),cat(d[p])]+=1
        for i in range(3):
            for j in range(3):
                n=M[i,j]; ok=(i==j)
                fc=("#e3efe9" if ok else "#fbe3d6") if n else "white"
                ax.add_patch(plt.Rectangle((j-0.47,i-0.47),0.94,0.94,fc=fc,ec="#bbbbbb" if n==0 else ("#009E73" if ok else "#D55E00"),lw=0.7))
                ax.text(j,i,str(n) if n else "·",ha="center",va="center",fontsize=9.5 if n else 8,fontweight="bold" if n else "normal",color=TINTA if n else "#aaaaaa")
        ax.set_xlim(-0.55,2.55); ax.set_ylim(2.55,-0.55); ax.set_aspect("equal")
        ax.set_xticks(range(3)); ax.set_xticklabels(names,fontsize=9,color=TINTA); ax.set_yticks(range(3)); ax.set_yticklabels(names,fontsize=9,color=TINTA)
        ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
        ax.set_title(f"{tit}\n{np.trace(M)}/32 same category",fontsize=9,pad=4,linespacing=1.1)
    axes[0].set_ylabel("EF of the expert reference",fontsize=9)
    fig.supxlabel("EF of the deployed system",fontsize=9,y=0.01)
    fig.subplots_adjust(left=0.135,right=0.995,top=0.83,bottom=0.17,wspace=0.12)
    save(fig,"fig_categorias")
fig_cohortes(); fig_dice(); fig_cajas_fe(); fig_categorias()
