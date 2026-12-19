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
    filas=[("Entrenamiento + validación\n(150 estudios)",[75,75,0,0]),
           ("Test (32 pacientes)",[4,10,10,8]),
           ("Tiempo y potencia (20)",[2,3,5,10])]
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
    ax.set_xlim(0,100); ax.set_xlabel("Estudios por fabricante (%)"); grid(ax,'x')
    h,l=ax.get_legend_handles_labels()
    fig.legend(h,l,loc="upper center",ncol=4,handlelength=1.4,columnspacing=1.4,borderaxespad=0.1)
    fig.subplots_adjust(left=0.30,right=0.985,top=0.86,bottom=0.27)
    save(fig,"fig_cohortes")

# ---------- fig_dice_cajas
def fig_dice():
    cfg=[("FP32",C_FP32,rd('orin_calidad_fp32.csv')),("FP16",C_FP16,rd('orin_calidad_fp16.csv')),
         ("INT8\nOrin",C_INT8,rd('orin_calidad_int8.csv')),("INT8\nXavier",C_INT8,rd('xavier_calidad_int8.csv'))]
    fig,axes=plt.subplots(1,3,figsize=(W2,2.35),sharey=True)
    for ax,(col,tit) in zip(axes,[("dice_VI","Ventrículo izquierdo"),("dice_MYO","Miocardio"),("dice_VD","Ventrículo derecho")]):
        for i,(lab,c,R) in enumerate(cfg):
            v=[float(r[col]) for r in R]
            caja(ax,v,i,c,w=0.56,seed=i,ms=4)
            ax.text(i,0.305,f"{st.median(v):.3f}",ha="center",va="bottom",fontsize=9,color=TINTA)
        ax.set_xticks(range(4)); ax.set_xticklabels([c[0] for c in cfg],color=TINTA)
        ax.set_title(tit,pad=3); grid(ax); ax.set_ylim(0.30,1.0); ax.set_xlim(-0.55,3.55)
        ax.axvline(1.5,color="#cccccc",linewidth=0.6,linestyle=(0,(3,3)))
    axes[0].set_ylabel("Dice frente al experto")
    axes[0].text(-0.5,0.345,"mediana",fontsize=9,color="#555555",style="italic",va="bottom")
    fig.subplots_adjust(left=0.07,right=0.995,top=0.92,bottom=0.15,wspace=0.06)
    save(fig,"fig_dice_cajas")

# ---------- fig_cajas_fe
def fe(f): return {r['paciente']:float(r['FE_IA_%'])-float(r['FE_medico_%']) for r in rd(f)}
def fig_cajas_fe():
    S=[("Orin Nano",[fe('A_fe_fp32.csv'),fe('A_fe_fp16.csv'),fe('orin_fe_int8.csv')]),
       ("Xavier NX",[fe('B_fe_fp32.csv'),fe('B_fe_fp16.csv'),fe('xavier_fe_int8.csv')])]
    fig,axes=plt.subplots(1,2,figsize=(W1,2.4),sharey=True)
    for ax,(nom,ds) in zip(axes,S):
        pac=sorted(ds[0]); xs=[]
        ax.axhline(0,color="#888888",linewidth=0.7)
        ax.axhspan(-5,5,color="#000000",alpha=0.045,linewidth=0)
        for i,(d,(k,(lab,c))) in enumerate(zip(ds,PREC.items())):
            v=[d[p] for p in pac]; xs.append(caja(ax,v,i,c,w=0.5,seed=3,ms=5))
            ax.text(i,21.3,f"{st.median(v):+.1f}",ha="center",fontsize=9,color=TINTA)
        for j,p in enumerate(pac):
            ax.plot([xs[0][j],xs[1][j],xs[2][j]],[ds[0][p],ds[1][p],ds[2][p]],color="#999999",linewidth=0.35,alpha=0.55,zorder=1)
        ax.set_xticks(range(3)); ax.set_xticklabels(["FP32","FP16","INT8"],color=TINTA)
        ax.set_title(nom,pad=3,fontweight="bold"); grid(ax); ax.set_ylim(-17,26); ax.set_xlim(-0.6,2.6)
    axes[0].set_ylabel("Error de FE, IA − experto (pp)")
    axes[0].text(-0.57,24.6,"mediana (pp)",fontsize=9,color="#555555",style="italic",ha="left",va="center")
    axes[1].text(2.62,-4.6,"±5 pp",fontsize=9,color="#555555",ha="right",va="bottom")
    fig.subplots_adjust(left=0.10,right=0.99,top=0.92,bottom=0.09,wspace=0.06)
    save(fig,"fig_cajas_fe")

# ---------- fig_categorias
def fig_categorias():
    med={r['paciente']:float(r['FE_medico_%']) for r in rd('A_fe_fp32.csv')}
    def ia(f): return {r['paciente']:float(r['FE_IA_%']) for r in rd(f)}
    cat=lambda x: 0 if x<=40 else (1 if x<50 else 2)
    S=[("FP32 y FP16 (ambas placas)",ia('A_fe_fp32.csv'),C_FP32),("INT8, Orin Nano",ia('orin_fe_int8.csv'),C_INT8),("INT8, Xavier NX",ia('xavier_fe_int8.csv'),C_INT8)]
    names=["≤40 %","41–49 %","≥50 %"]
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
        ax.set_title(f"{tit}\n{np.trace(M)}/32 en su categoría",fontsize=9,pad=4,linespacing=1.1)
    axes[0].set_ylabel("FE de la referencia experta",fontsize=9)
    fig.supxlabel("FE del sistema desplegado",fontsize=9,y=0.01)
    fig.subplots_adjust(left=0.135,right=0.995,top=0.83,bottom=0.17,wspace=0.12)
    save(fig,"fig_categorias")
fig_cohortes(); fig_dice(); fig_cajas_fe(); fig_categorias()
