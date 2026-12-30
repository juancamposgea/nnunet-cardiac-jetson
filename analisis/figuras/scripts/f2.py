from estilo import *
from tdat import *
import csv, statistics as st
def rd(f): return list(csv.DictReader(open(D+f)))
def linreg(x,y):
    x=np.array(x,float); y=np.array(y,float); b,a=np.polyfit(x,y,1); r2=1-((y-(a+b*x))**2).sum()/((y-y.mean())**2).sum(); return b,a,r2
ENG=['fp32','fp16','int8']
O20=por_paciente(carga('orin_t20.json'),'t20'); X20=por_paciente(carga('xavier_t20.json'),'t20')
OT=por_paciente(carga('orin_test.json'),'test'); XT=por_paciente(carga('xavier_test.json'),'test')
cm=carga('colab_test_desglose.json')[3:]; CT=por_paciente(cm,'test')['colab']
# GPU Compute Time, mediana (registros/orin/log_perfil_*.txt y registros/xavier/oct2026/log_lat_*.txt)
TRT={'o':{'fp32':21.20,'fp16':10.76,'int8':10.52},'x':{'fp32':57.60,'fp16':24.60,'int8':21.50}}
NP=615.1
YS=[0,1,2,3.5,4.5,5.5]
def placas(ax,x):
    ax.text(x,1,"Orin Nano",rotation=90,va="center",ha="center",fontweight="bold",transform=ax.get_yaxis_transform())
    ax.text(x,4.5,"Xavier NX",rotation=90,va="center",ha="center",fontweight="bold",transform=ax.get_yaxis_transform())

# ---------- fig_tiempo (descomposicion, cohorte de tiempo)
def fig_tiempo():
    host=[];ovh=[];mot=[];tot=[]
    for d,k in ((O20,'o'),(X20,'x')):
        for e in ENG:
            h=media(d[e],'pre')+media(d[e],'rec'); m=NP*TRT[k][e]/1000; o=media(d[e],'inf')-m
            host.append(h);ovh.append(o);mot.append(m);tot.append(media(d[e],'tot'))
    fig,ax=plt.subplots(figsize=(W1,2.35))
    left=np.zeros(6)
    for v,c,lab,ht in ((host,C_HOST,"Host pre- and post-processing",""),(ovh,C_OVH,"Inference overhead","////"),(mot,C_MOT,"Engine compute","")):
        ax.barh(YS,v,left=left,height=0.74,color=c,edgecolor="white",linewidth=1.0,label=lab,hatch=ht)
        for y,l,x in zip(YS,left,v):
            if x>6: ax.text(l+x/2,y,f"{x:.1f}",ha="center",va="center",fontsize=9,color="white" if c==C_MOT else TINTA)
        left+=np.array(v)
    for y,t,h,m in zip(YS,tot,host,mot):
        ax.text(t+1.2,y-0.13,f"{t:.1f} s",va="center",fontsize=9,fontweight="bold")
        ax.text(t+1.2,y+0.22,f"engine: {m/t*100:.0f}%",va="center",fontsize=9,color="#555555")
    ax.set_yticks(YS); ax.set_yticklabels(["FP32","FP16","INT8"]*2,color=TINTA); ax.invert_yaxis()
    ax.set_xlim(0,108); ax.set_xlabel("Time per study (s), mean of 20 patients"); grid(ax,'x'); placas(ax,-0.115)
    fig.legend(loc="upper center",ncol=3,handlelength=1.1,columnspacing=0.7,handletextpad=0.4,borderaxespad=0.1)
    fig.subplots_adjust(left=0.15,right=0.99,top=0.89,bottom=0.17)
    save(fig,"fig_tiempo"); print('host',np.round(host,2),'ovh',np.round(ovh,2),'mot',np.round(mot,2),'tot',np.round(tot,2), 'suelo', np.round(np.array(host)+np.array(ovh),1))

# ---------- fig_suelo
def fig_suelo():
    fig,ax=plt.subplots(figsize=(W1*0.8,2.5))
    for d,k,c,nom in ((O20,'o',C_ORIN,"Orin Nano"),(X20,'x',C_XAV,"Xavier NX")):
        xs=[TRT[k][e] for e in ENG]; ys=[media(d[e],'tot') for e in ENG]
        fl=[media(d[e],'tot')-NP*TRT[k][e]/1000 for e in ENG]; f0=st.mean(fl)
        xx=np.array([0,max(xs)*1.06]); ax.plot(xx,f0+NP*xx/1000,color=c,linewidth=1.0,zorder=2)
        ax.plot(0,f0,marker="s",ms=5,color=c,zorder=4,clip_on=False)
        ax.text(1.2,f0-1.5,f"floor ≈ {f0:.0f} s",color=c,fontsize=9,va="top",fontweight="bold")
        for e,x,y in zip(ENG,xs,ys):
            ax.plot(x,y,marker="o",ms=5.5,mfc=PREC[e][1],mec="white",mew=0.8,zorder=5)
        ax.text(xs[0]+1.2,ys[0],nom,color=c,fontweight="bold",va="center",fontsize=9)
        print(nom,'suelos',np.round(fl,1),'medio',round(f0,1),'pct suelo/int8',f0/ys[2])
    for e in ENG: ax.plot([],[],marker="o",ms=5.5,mfc=PREC[e][1],mec="white",ls="",label=PREC[e][0])
    ax.legend(loc="lower right",handletextpad=0.2)
    ax.set_xlim(0,70); ax.set_ylim(0,97); ax.set_xlabel("Engine latency per patch (ms)"); ax.set_ylabel("Time per study (s)"); grid(ax)
    fig.subplots_adjust(left=0.13,right=0.98,top=0.97,bottom=0.16)
    save(fig,"fig_suelo")

# ---------- fig_modelo (por volumen, dos placas)
def fig_modelo():
    fig,axes=plt.subplots(1,2,figsize=(W2,2.6),sharex=True)
    out={}
    for ax,(f,nom,k) in zip(axes,(('orin_t20.json',"Orin Nano",'o'),('xavier_t20.json',"Xavier NX",'x'))):
        med=carga(f)
        for e in ENG:
            v=volumenes(med,'t20',e); x=np.array([a for a,b in v]); y=np.array([b for a,b in v])
            b,a,r2=linreg(x,y); res=y-(a+b*x); keep=np.abs(res)<1.0
            if (~keep).sum(): b,a,r2=linreg(x[keep],y[keep])
            out[k,e]=(b*1000,a*1000,r2,int((~keep).sum()))
            ax.scatter(x[keep],y[keep],s=5,color=PREC[e][1],alpha=0.35,linewidths=0,zorder=3)
            if (~keep).sum(): ax.scatter(x[~keep],y[~keep],s=14,marker="x",color=PREC[e][1],linewidths=0.8,zorder=4)
            xx=np.array([0,60]); ax.plot(xx,a+b*xx,color=PREC[e][1],linewidth=1.0,zorder=2,label=f"{PREC[e][0]}: {b*1000:.1f} ms per patch")
        ax.set_title(nom,fontweight="bold",pad=3); ax.set_xlabel("320×320 patches per volume"); grid(ax); ax.set_xlim(0,60); ax.set_ylim(0,1.36*(out[k,'fp32'][1]+60*out[k,'fp32'][0])/1000)  # hueco para la leyenda
        ax.legend(loc="upper left",handlelength=1.2,borderaxespad=0.3,fontsize=9)
    axes[0].set_ylabel("Inference time per volume (s)")
    fig.subplots_adjust(left=0.065,right=0.985,top=0.92,bottom=0.15,wspace=0.13)
    save(fig,"fig_modelo"); 
    for k,v in out.items(): print(k,'b %.2f a %.1f r2 %.4f fuera %d'%v, 'dif trtexec %.2f'%(v[0]-TRT[k[0]][k[1]]))
    return out

# ---------- fig_tiempo_colab
def fig_tiempo_colab(mod):
    fig,axes=plt.subplots(1,3,figsize=(W2,2.95),sharey=True)
    cg=media(CT,'inf'); cc=media(CT,'tot')-cg
    nvol=st.mean(x['nvol'] for x in OT['fp32'].values()); npt=media(OT['fp32'],'npatch')
    for ax,e in zip(axes,ENG):
        og=media(OT[e],'inf'); oc=media(OT[e],'tot')-og; xg=media(XT[e],'inf'); xc=media(XT[e],'tot')-xg
        est=(mod['o',e][0]*npt+mod['o',e][1]*nvol)/1000
        for i,(cpu,gpu,nom) in enumerate(((cc,cg,"Tesla T4\n(PyTorch)"),(oc,og,"Orin\nNano"),(xc,xg,"Xavier\nNX"))):
            ax.bar(i,cpu,width=0.62,color=C_HOST,edgecolor="white",linewidth=1)
            ax.bar(i,gpu,bottom=cpu,width=0.62,color=PREC[e][1] if i else C_T4,edgecolor="white",linewidth=1,hatch="" )
            ax.text(i,cpu/2,f"{cpu:.1f}",ha="center",va="center",fontsize=9); ax.text(i,cpu+est/2 if i==1 else cpu+gpu/2,f"{gpu:.1f}",ha="center",va="center",fontsize=9,color="white" if (i==0 or e!='fp16') else TINTA)
            ax.text(i,cpu+gpu+1.2,f"{cpu+gpu:.1f} s",ha="center",fontsize=9,fontweight="bold")
            if i: ax.text(i,cpu+gpu+7.6,f"GPU ×{gpu/cg:.2f}\nCPU ×{cpu/cc:.2f}",ha="center",fontsize=9,color="#444444",linespacing=1.05)
        ax.plot([0.62,1.38],[oc+est,oc+est],color=TINTA,linewidth=1.0,linestyle=(0,(2,1.5)),zorder=6)
        ax.set_xticks(range(3)); ax.set_xticklabels(["Tesla T4\n(PyTorch)","Orin\nNano","Xavier\nNX"],color=TINTA)
        ax.set_title(f"{PREC[e][0]} engine",pad=3,fontweight="bold"); grid(ax); ax.set_ylim(0,91); ax.set_xlim(-0.5,2.5)
        print(e,'colab cpu %.2f gpu %.2f | orin cpu %.2f gpu %.2f est %.2f (x%.2f) | xav cpu %.2f gpu %.2f'%(cc,cg,oc,og,est,est/cg,xc,xg), 'x tot',(oc+og)/(cc+cg),(xc+xg)/(cc+cg),'xGPU',og/cg,xg/cg,'xCPU',oc/cc,xc/cc)
    axes[0].set_ylabel("Time per study (s)")
    from matplotlib.patches import Patch; from matplotlib.lines import Line2D
    hs=[Patch(fc=C_HOST,label="Host (CPU)"),Patch(fc=C_T4,label="Inference (GPU), color by engine"),Line2D([],[],color=TINTA,linewidth=1.0,linestyle=(0,(2,1.5)),label="Orin Nano with locked clocks (model estimate)")]
    fig.legend(handles=hs,loc="upper center",ncol=2,handlelength=1.6,columnspacing=1.6,borderaxespad=0.1)
    fig.subplots_adjust(left=0.07,right=0.995,top=0.79,bottom=0.13,wspace=0.05)
    save(fig,"fig_tiempo_colab")

# ---------- fig_paciente
def fig_paciente():
    e='fp16'
    orden=sorted(XT['fp32'],key=lambda p: XT['fp32'][p]['tot'])
    fig,(ax,bx)=plt.subplots(1,2,figsize=(W2,2.45),gridspec_kw={"width_ratios":[3.4,1],"wspace":0.04},sharey=True)
    S=[("Tesla T4 (PyTorch)",C_T4,[CT[p]['tot'] for p in orden],"s"),("Orin Nano FP16",C_ORIN,[OT[e][p]['tot'] for p in orden],"o"),("Xavier NX FP16",C_XAV,[XT[e][p]['tot'] for p in orden],"^")]
    npch=[XT[e][p]['npatch'] for p in orden]
    for i,(nom,c,v,mk) in enumerate(S):
        ax.plot(range(1,33),v,color=c,linewidth=1.0,marker=mk,ms=3.2,label=nom,zorder=3)
        ax.axhline(st.mean(v),color=c,linewidth=0.7,linestyle=(0,(3,2)),zorder=1)
        caja(bx,v,i,c,w=0.55,seed=i,ms=4)
        bx.text(i,max(v)+3,f"{st.mean(v):.1f}",ha="center",fontsize=9,fontweight="bold")
    for xpos,pp in zip(range(1,33),[PPS['test'][p] for p in orden]):
        ax.text(xpos,1.5,str(pp),ha="center",va="bottom",fontsize=9,color="#666666")
    ax.set_xlim(0,33); ax.set_ylim(0,112); ax.set_xticks([1,5,10,15,20,25,30,32]); grid(ax); grid(bx)
    ax.set_xlabel("Test patient, in increasing order of time on the Xavier NX (above the axis, patches per slice)"); ax.set_ylabel("Time per study (s)")
    ax.legend(loc="upper left",ncol=1,handlelength=1.8)
    bx.set_xticks(range(3)); bx.set_xticklabels(["T4","Orin","Xavier"],color=TINTA); bx.set_xlim(-0.6,2.6)
    bx.text(1,108,"mean (s)",ha="center",fontsize=9,color="#555555",style="italic")
    fig.subplots_adjust(left=0.065,right=0.995,top=0.97,bottom=0.16)
    save(fig,"fig_paciente")
    import math
    def rk(v): 
        o=sorted(range(len(v)),key=lambda i:v[i]); r=[0]*len(v)
        for k,i in enumerate(o): r[i]=k
        return r
    def sp(a,b): return np.corrcoef(rk(a),rk(b))[0,1]
    print('spearman T4-Orin %.3f T4-Xav %.3f Orin-Xav %.3f'%(sp(S[0][2],S[1][2]),sp(S[0][2],S[2][2]),sp(S[1][2],S[2][2])))
    for nom,c,v,mk in S: print(nom,'r(npatch)=%.3f'%np.corrcoef(npch,v)[0,1],'r(nvol)=%.3f'%np.corrcoef([XT[e][p]['nvol'] for p in orden],v)[0,1],'min %.1f max %.1f'%(min(v),max(v)))
    for d,nm in ((O20,'orin t20'),(X20,'xav t20')):
        for e2 in ENG:
            ps=sorted(d[e2]); print(nm,e2,'r(npatch)=%.3f r(nvol)=%.3f'%(np.corrcoef([d[e2][p]['npatch'] for p in ps],[d[e2][p]['tot'] for p in ps])[0,1],np.corrcoef([d[e2][p]['nvol'] for p in ps],[d[e2][p]['tot'] for p in ps])[0,1]))
fig_tiempo(); fig_suelo(); mod=fig_modelo(); fig_tiempo_colab(mod); fig_paciente()
import json; json.dump({f"{k[0]}_{k[1]}":v for k,v in mod.items()},open(D+'modelo_vol.json','w'))
