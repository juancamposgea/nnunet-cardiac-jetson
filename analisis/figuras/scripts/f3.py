from estilo import *
from meta import *
import csv, re, json, datetime as dt, statistics as st
from collections import defaultdict
import os as _os
_RAIZ = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
D = _os.path.join(_RAIZ, 'datos') + '/'
def rd(f): return list(csv.DictReader(open(D+f)))
V=defaultdict(lambda: defaultdict(dict))
for r in csv.reader(open(D+'vol_test32.csv')):
    if r[0]!='precision': V[r[0]][r[1]][int(r[2])]=float(r[3])
med={r['paciente']:float(r['FE_medico_%']) for r in rd('A_fe_fp32.csv')}
EXP=defaultdict(dict)
for r in rd('orin_calidad_fp32.csv'): EXP[r['paciente']][int(r['frame'])]=float(r['vol_VI_medico_ml'])

# ---------- fig_volumen
def fig_volumen():
    low=min(med,key=med.get)
    pacs=sorted({low,'B0H7V0','C5L0R0','K5K6N1','A5C2D2','D1S5T8'},key=lambda p:med[p]); print('volumen pacs',[(p,round(med[p],1)) for p in pacs])
    fig,axes=plt.subplots(2,3,figsize=(W2,4.5))
    for ax,p in zip(axes.flat,pacs):
        n=len(V['fp32'][p]); x=list(range(n))
        for k,c,lw,lab,z in (('colab',C_REF,1.0,"Reference predictor (T4)",2),('fp32',C_FP32,1.3,"FP32 / FP16",3),('int8',C_INT8,1.3,"INT8",3)):
            y=[V[k][p][i] for i in x]; ax.plot(x,y,color=c,linewidth=lw,label=lab,zorder=z,linestyle="-" if k!='colab' else (0,(4,1.5)))
            if k!='colab':
                for idx in (int(np.argmax(y)),int(np.argmin(y))):
                    ax.plot(idx,y[idx],marker="o",ms=3.8,mfc="white",mec=c,mew=1.0,zorder=5)
        y=[V['fp32'][p][i] for i in x]
        for idx in (int(np.argmax(y)),int(np.argmin(y))):
            ax.axvspan(idx-1,idx+1,color=C_FP32,alpha=0.10,linewidth=0)
        ex=EXP[p]; ax.plot(list(ex),list(ex.values()),ls="",marker="D",ms=4.5,color=C_EXP,zorder=6,label="Expert (2 frames)",clip_on=False)
        fe_i=(max(y)-min(y))/max(y)*100
        yi=[V['int8'][p][i] for i in x]; fe8=(max(yi)-min(yi))/max(yi)*100
        ax.set_title(f"{p}\nEF: expert {med[p]:.1f}%\nFP32 {fe_i:.1f}% · INT8 {fe8:.1f}%",fontsize=9,pad=4,linespacing=1.1)
        grid(ax); ax.set_xlim(-0.5,n-0.5); ax.set_ylim(0,None)
    for ax in axes[1]: ax.set_xlabel("Frame of the cardiac cycle")
    for ax in axes[:,0]: ax.set_ylabel("LV volume (mL)")
    h,l=axes[0,0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper center",ncol=4,handlelength=1.8,columnspacing=1.5,borderaxespad=0.1)
    fig.subplots_adjust(left=0.07,right=0.99,top=0.82,bottom=0.09,wspace=0.22,hspace=0.62)
    save(fig,"fig_volumen")

# ---------- fig_mecanismo
def fig_mecanismo():
    P=sorted(med)
    e_max=[(max(V['int8'][p].values())/max(V['fp32'][p].values())-1)*100 for p in P]
    e_min=[(min(V['int8'][p].values())/min(V['fp32'][p].values())-1)*100 for p in P]
    fe32=[(1-min(V['fp32'][p].values())/max(V['fp32'][p].values()))*100 for p in P]
    fe8=[(1-min(V['int8'][p].values())/max(V['int8'][p].values()))*100 for p in P]
    d=[b-a for a,b in zip(fe32,fe8)]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(W1,2.5))
    lim=(-62,6); ax.plot(lim,lim,color="#888888",linewidth=0.8,linestyle=(0,(3,2)))
    ax.fill_between(lim,lim,[lim[0]]*2,color=C_INT8,alpha=0.07,linewidth=0)
    ax.scatter(e_max,e_min,s=14,color=C_INT8,alpha=0.8,linewidths=0,zorder=3)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal"); grid(ax); grid(ax,'x')
    ax.set_xlabel("Loss of maximum volume (%)"); ax.set_ylabel("Loss of minimum volume (%)")
    nb=sum(a<b for a,b in zip(e_min,e_max))
    # derecha: dFE medido frente a FE del paciente + sensibilidad
    bx.axhline(0,color="#888888",linewidth=0.7)
    bx.scatter(fe32,d,s=14,color=C_INT8,alpha=0.8,linewidths=0,zorder=3,label="Test patients")
    xx=np.linspace(20,85,50); k=st.median(e_max)-st.median(e_min)
    bx.plot(xx,(1-xx/100)*k,color=TINTA,linewidth=1.0,label=f"$(1-\\mathrm{{EF}})\\cdot{k:.1f}$ pp")
    for u in (40,50): bx.axvline(u,color="#bbbbbb",linewidth=0.6,linestyle=(0,(2,2)))
    bx.set_xlabel("Patient EF with FP32 (%)"); bx.set_ylabel("EF change with INT8 (pp)"); grid(bx); bx.set_xlim(20,85); bx.set_ylim(-7,25)
    bx.legend(loc="upper right",handlelength=1.4,borderaxespad=0.2,fontsize=9)
    panel(ax,"a",x=-0.16); panel(bx,"b",x=-0.14)
    fig.subplots_adjust(left=0.11,right=0.99,top=0.91,bottom=0.17,wspace=0.38)
    save(fig,"fig_mecanismo")
    lin=[(1-f/100)*(a-b) for f,a,b in zip(fe32,e_max,e_min)]
    print('mecanismo: med emax %.1f emin %.1f nb %d; dFE mean %.2f med %.2f; corr(lineal,medido)=%.3f'%(st.median(e_max),st.median(e_min),nb,st.mean(d),st.median(d),np.corrcoef(lin,d)[0,1]))
    lo=[x for f,x in zip(fe32,d) if f<50]; hi=[x for f,x in zip(fe32,d) if f>=50]
    print('dFE FE<50: n=%d mean %.2f med %.2f | >=50: n=%d mean %.2f med %.2f'%(len(lo),st.mean(lo),st.median(lo),len(hi),st.mean(hi),st.median(hi)))

# ---------- fig_capas
def fig_capas():
    YS=[0,1,2,3.5,4.5,5.5]; cats=["Convoluciones","Normalizacion + activacion","Reformateo y copias"]
    labs=["Convolutions","Normalization + activation","Reformatting and copies"]; cols=[C_MOT,C_FP16,C_HOST]; hts=["","","////"]
    M=[]
    for f in ('orin_perfil_resumen.csv','xavier_perfil_resumen.csv'):
        R=rd(f)
        for e in ('fp32','fp16','int8'):
            M.append([float(next(r['ms_por_inferencia'] for r in R if r['engine']=='perfil_'+e and r['categoria']==c)) for c in cats])
    M=np.array(M); fig,ax=plt.subplots(figsize=(W1,2.3)); left=np.zeros(6)
    for j in range(3):
        ax.barh(YS,M[:,j],left=left,height=0.74,color=cols[j],edgecolor="white",linewidth=1,label=labs[j],hatch=hts[j])
        for y,l,x in zip(YS,left,M[:,j]):
            if x>2.6: ax.text(l+x/2,y,f"{x:.1f}",ha="center",va="center",fontsize=9,color="white" if j==0 else TINTA)
        left+=M[:,j]
    for y,t in zip(YS,left): ax.text(t+0.8,y,f"{t:.2f} ms",va="center",fontsize=9,fontweight="bold")
    ax.set_yticks(YS); ax.set_yticklabels(["FP32","FP16","INT8"]*2,color=TINTA); ax.invert_yaxis(); ax.set_xlim(0,68); grid(ax,'x')
    ax.set_xlabel("Engine latency per inference (ms)")
    ax.text(-0.115,1,"Orin Nano",rotation=90,va="center",ha="center",fontweight="bold",transform=ax.get_yaxis_transform())
    ax.text(-0.115,4.5,"Xavier NX",rotation=90,va="center",ha="center",fontweight="bold",transform=ax.get_yaxis_transform())
    fig.legend(loc="upper center",ncol=3,handlelength=1.3,columnspacing=1.2,borderaxespad=0.1)
    fig.subplots_adjust(left=0.15,right=0.99,top=0.89,bottom=0.17)
    save(fig,"fig_capas"); print(np.round(M,3), np.round(M.sum(1),3))

# ---------- fig_energia
def fig_energia():
    YS=[0,1,2,3.5,4.5,5.5]
    pot=[10.72,9.38,9.11,11.53,8.74,8.31]; t=[44.17,37.71,37.58,88.60,63.98,61.67]; ene=[p*x for p,x in zip(pot,t)]; rep=[6.49,5.47]
    cols=[C_FP32,C_FP16,C_INT8]*2
    fig,(ax,bx)=plt.subplots(1,2,figsize=(W1,2.15))
    for a,v,lab,lim,fmt in ((ax,pot,"Mean power under load (W)",14.5,"{:.2f}"),(bx,ene,"Energy per study (J)",1230,"{:.0f}")):
        a.barh(YS,v,height=0.74,color=cols,edgecolor="white",linewidth=1)
        for y,x in zip(YS,v): a.text(x+lim*0.015,y,fmt.format(x),va="center",fontsize=9,fontweight="bold")
        a.set_yticks(YS); a.set_yticklabels(["FP32","FP16","INT8"]*2,color=TINTA); a.invert_yaxis(); a.set_xlim(0,lim); a.set_xlabel(lab); grid(a,'x')
    for val,(y0,y1) in zip(rep,((0,2),(3.5,5.5))):
        ax.plot([val,val],[y0-0.42,y1+0.42],color=TINTA,linewidth=0.9,linestyle=(0,(2,2)))
    ax.text(rep[0]-0.25,-0.62,"idle",fontsize=9,color=TINTA,ha="center",va="bottom")
    ax.text(-0.24,1,"Orin Nano",rotation=90,va="center",ha="center",fontweight="bold",transform=ax.get_yaxis_transform())
    ax.text(-0.24,4.5,"Xavier NX",rotation=90,va="center",ha="center",fontweight="bold",transform=ax.get_yaxis_transform())
    bx.set_yticklabels([])
    panel(ax,"a",x=0.0,y=1.02); panel(bx,"b",x=0.0,y=1.02)
    fig.subplots_adjust(left=0.15,right=0.985,top=0.92,bottom=0.18,wspace=0.12)
    save(fig,"fig_energia"); print('energia',np.round(ene,0))

# ---------- fig_decision
def fig_decision():
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    pts=[("Orin FP32",0.8728,44.17,474,C_ORIN,"o",C_FP32),("Orin FP16",0.8729,37.71,354,C_ORIN,"o",C_FP16),("Orin INT8",0.8133,37.58,342,C_ORIN,"o",C_INT8),
         ("Xavier FP32",0.8728,88.60,1022,C_XAV,"^",C_FP32),("Xavier FP16",0.8728,63.98,559,C_XAV,"^",C_FP16),("Xavier INT8",0.8055,61.67,513,C_XAV,"^",C_INT8)]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(W1,2.75),sharey=True)
    for a,k,lab,lim in ((ax,2,"Time per study (s)",(25,100)),(bx,3,"Energy per study (J)",(250,1150))):
        a.axhline(0.887,color=C_REF,linewidth=0.9,linestyle=(0,(4,2)))
        for p in pts:
            a.plot(p[k],p[1],marker=p[5],ms=8,mfc=p[6],mec="white",mew=0.9,zorder=4,ls="")
        a.set_xlim(lim); a.set_ylim(0.79,0.90); a.set_xlabel(lab); grid(a); grid(a,'x')
    ax.set_ylabel("Mean Dice against the expert")
    mk=lambda m,t: Line2D([],[],ls="",marker=m,ms=7,mfc="#555555",mec="white",label=t)
    h1=[Patch(fc=PREC[e][1],label=PREC[e][0]) for e in ("fp32","fp16","int8")]
    h2=[mk("o","Orin Nano"),mk("^","Xavier NX"),Line2D([],[],color=C_REF,linewidth=0.9,linestyle=(0,(4,2)),label="Reference predictor (T4)")]
    fig.legend(handles=h1,loc="upper center",bbox_to_anchor=(0.55,1.0),ncol=3,handlelength=1.1,handletextpad=0.5,columnspacing=1.8,borderaxespad=0.1)
    fig.legend(handles=h2,loc="upper center",bbox_to_anchor=(0.55,0.93),ncol=3,handlelength=1.8,handletextpad=0.5,columnspacing=1.8,borderaxespad=0.1)
    panel(ax,"a",x=0.0,y=1.02); panel(bx,"b",x=0.03,y=1.02)
    fig.subplots_adjust(left=0.105,right=0.985,top=0.78,bottom=0.145,wspace=0.09)
    save(fig,"fig_decision")

# ---------- fig_trazas
def leer(f,fmt_t):
    T=[];P=[];G=[]
    for line in open(D+f):
        m=re.match(r'(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d) ',line)
        pw=re.search(r'VDD_IN (\d+)mW',line); gt=re.search(r'(?:gpu|GPU)@([\d.]+)C',line)
        if not(m and pw and gt): continue
        T.append(dt.datetime.strptime(m.group(1),"%m-%d-%Y %H:%M:%S")); P.append(int(pw.group(1))/1000); G.append(float(gt.group(1)))
    t0=T[0]; return t0,np.array([(t-t0).total_seconds() for t in T]),np.array(P),np.array(G)
def mm(y,n):
    k=np.ones(n)/n; return np.convolve(y,k,mode='same')
def fig_trazas():
    O=[("reposo","10-06-2026 21:39:58","10-06-2026 21:40:18"),("fp32","10-06-2026 21:40:25","10-06-2026 21:43:05"),("fp16","10-06-2026 21:43:25","10-06-2026 21:45:41"),("int8","10-06-2026 21:46:02","10-06-2026 21:48:17")]
    def vj(f): return [(v['etiqueta'],v['inicio'],v['fin']) for v in json.load(open(D+f))]
    S=[("Orin Nano · short campaign",'orin_tegra_potencia.log',O,20,60),("Xavier NX · short campaign",'xavier_tegra_corta.log',vj('xavier_ventanas_corta.json'),20,60),("Xavier NX · long campaign",'xavier_tegra_larga.log',vj('xavier_ventanas_larga.json'),120,600)]
    fig,axes=plt.subplots(2,3,figsize=(W2,3.1),sharey='row',gridspec_kw={"height_ratios":[1.9,1],"width_ratios":[1.3,1.3,1],"hspace":0.10,"wspace":0.05})
    for j,(tit,f,vent,nmm,tick) in enumerate(S):
        t0,T,P,G=leer(f,None); a,b=axes[0,j],axes[1,j]
        a.plot(T/60,P,color="#9fb8c8",linewidth=0.35,zorder=2)
        a.plot(T/60,mm(P,nmm),color=TINTA,linewidth=1.0,zorder=3)
        b.plot(T/60,G,color="#444444",linewidth=0.5)
        for et,i,fn in vent:
            x0=(dt.datetime.strptime(i,"%m-%d-%Y %H:%M:%S")-t0).total_seconds()/60; x1=(dt.datetime.strptime(fn,"%m-%d-%Y %H:%M:%S")-t0).total_seconds()/60
            c=PREC[et][1] if et in PREC else "#999999"
            for ax in (a,b): ax.axvspan(x0,x1,color=c,alpha=0.16,linewidth=0,zorder=1)
            sel=(T/60>=x0)&(T/60<x1)  # sin la muestra del borde final, como en potencia_por_precision.csv
            if et in PREC:
                a.text((x0+x1)/2,23.6,f"{PREC[et][0]}\n{P[sel].mean():.2f} W",ha="center",va="top",fontsize=9,linespacing=1.05)
                print(tit,et,'P %.2f max %.2f | T mean %.1f max %.1f min %.1f | n %d'%(P[sel].mean(),P[sel].max(),G[sel].mean(),G[sel].max(),G[sel].min(),sel.sum()))
            else: print(tit,et,'P %.2f T %.1f'%(P[sel].mean(),G[sel].mean()))
        a.set_title(tit,fontsize=9,pad=3,fontweight="bold"); a.set_xlim(0,T[-1]/60); b.set_xlim(0,T[-1]/60)
        a.set_ylim(4,24); a.set_yticks([5,10,15,20]); b.set_ylim(40,63); grid(a); grid(b); a.set_xticklabels([]); b.set_xlabel("Time (min)")
        print(tit,'dur %.1f min, n=%d'%(T[-1]/60,len(T)))
    axes[0,0].set_ylabel("Input power (W)"); axes[1,0].set_ylabel("GPU temp. (°C)")
    fig.subplots_adjust(left=0.07,right=0.995,top=0.92,bottom=0.13)
    save(fig,"fig_trazas")
fig_volumen(); fig_mecanismo(); fig_capas(); fig_energia(); fig_decision(); fig_trazas()
