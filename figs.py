import csv, statistics as st, numpy as np, matplotlib
from collections import defaultdict
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":9,"font.family":"serif","axes.grid":True,
                     "grid.alpha":0.3,"figure.dpi":200})

runs=defaultdict(list); percore=defaultdict(list)
for fn in ("ljq_2473023.csv","ljq512_2473024.csv","check343.csv"):
    slot=0; seen=set()
    for line in open(fn):
        f=line.strip().split(",")
        if f[0]=="#percore" and len(f)>5 and f[1]!="P":
            percore[int(f[1])].append((int(f[3]),int(float(f[4])),float(f[5])))
        if len(f)<9 or f[0] not in ("serial","parallel"): continue
        P,N,idx=int(f[1]),int(f[2]),int(f[5])
        if idx==0:
            while (P,N,slot) in seen: slot+=1
            seen.add((P,N,slot))
        runs[(P,N,slot)].append((idx,float(f[6]),int(f[7]),float(f[8])))

ser=[v for k,v in sorted(runs.items()) if k[0]==1 and k[1]==8000]
c343=[v for k,v in runs.items() if k[1]==343][0]
par={P:[v for k,v in runs.items() if k[0]==P and k[1]==8000][0] for P in (8,64,512)}
base=st.mean([st.median([t for i,_,_,t in v if i>0]) for v in ser])

# ---- Fig 1: descent + validation + acceptance decay -------------------
fig,ax=plt.subplots(1,3,figsize=(9.6,2.75))
for i,v in enumerate(ser):
    ax[0].plot(*zip(*[(i_,e) for i_,e,_,_ in v]),lw=1.2,label=f"seed {i+1}")
ax[0].set_xlabel("sweep"); ax[0].set_ylabel("$E/N$")
ax[0].set_title("Serial quench, $N=8000$"); ax[0].legend(fontsize=7)
ax[1].plot(*zip(*[(i_,e) for i_,e,_,_ in c343]),lw=1.3,color="C3")
for y in (-2.5,-3.5): ax[1].axhline(y,ls=":",c="gray",lw=0.8)
ax[1].set_xlabel("sweep"); ax[1].set_ylabel("$E/N$")
ax[1].set_title("Validation, $N=343$")
ax[2].semilogy(*zip(*[(i_,a) for i_,_,a,_ in ser[0] if i_>0]),lw=1.2)
ax[2].set_xlabel("sweep"); ax[2].set_ylabel("accepted moves")
ax[2].set_title("Acceptance decay")
fig.tight_layout(); fig.savefig("fig1_descent.png")

# ---- Fig 2: all schemes ------------------------------------------------
fig,ax=plt.subplots(1,2,figsize=(7.4,2.9))
ax[0].plot(*zip(*[(i_,e) for i_,e,_,_ in ser[0]]),lw=1.4,label="serial",c="k")
for P,c in zip((8,64,512),("C0","C1","C2")):
    ax[0].plot(*zip(*[(i_,e) for i_,e,_,_ in par[P]]),lw=1.1,ls="--",
               label=f"8-color, $P={P}$",c=c)
ax[0].set_xlabel("sweep"); ax[0].set_ylabel("$E/N$")
ax[0].set_title("Energy descent, all schemes"); ax[0].legend(fontsize=7)
ax[1].plot(*zip(*[(i_,e) for i_,e,_,_ in ser[0][80:]]),lw=1.4,c="k",label="serial")
for P,c in zip((8,64,512),("C0","C1","C2")):
    ax[1].plot(*zip(*[(i_,e) for i_,e,_,_ in par[P][80:]]),lw=1.1,ls="--",c=c,
               label=f"$P={P}$")
ax[1].set_xlabel("sweep"); ax[1].set_title("Final 20 sweeps (detail)")
ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig("fig2_schemes.png")

# ---- Fig 4: speedup / efficiency / Karp-Flatt --------------------------
Ps=[1,8,64,512]
tm=[base]+[st.median([t for i,_,_,t in par[P] if i>0]) for P in (8,64,512)]
S=[base/t for t in tm]
E=[100*s/p for s,p in zip(S,Ps)]
KF=[0]+[((1/s)-(1/p))/(1-1/p) for s,p in zip(S[1:],Ps[1:])]
fig,ax=plt.subplots(1,3,figsize=(9.6,2.75))
ax[0].loglog(Ps,Ps,"k:",lw=1,label="ideal")
ax[0].loglog(Ps,S,"o-",lw=1.4,ms=5,label="measured")
ax[0].axhline(64,color="C3",ls="--",lw=1,label="64-cell ceiling")
ax[0].set_xlabel("$P$"); ax[0].set_ylabel("speedup"); ax[0].legend(fontsize=7)
ax[0].set_title("Speedup")
ax[1].semilogx(Ps,E,"o-",lw=1.4,ms=5)
ax[1].axhline(12.5,color="C3",ls="--",lw=1)
ax[1].text(70,14.5,"12.5% ceiling at $P=512$",fontsize=7,color="C3")
ax[1].set_xlabel("$P$"); ax[1].set_ylabel("efficiency (%)")
ax[1].set_title("Efficiency")
ax[2].semilogx(Ps[1:],KF[1:],"o-",lw=1.4,ms=5,color="C1")
ax[2].set_xlabel("$P$"); ax[2].set_ylabel("Karp–Flatt $e$")
ax[2].set_title("Serial fraction")
for p,k in zip(Ps[1:],KF[1:]): ax[2].annotate(f"{k:.3f}",(p,k),
    textcoords="offset points",xytext=(0,7),ha="center",fontsize=7)
fig.tight_layout(); fig.savefig("fig4_speedup.png")

# ---- Fig 5: load distribution -----------------------------------------
fig,ax=plt.subplots(1,3,figsize=(9.6,2.6))
for a,P in zip(ax,(8,64,512)):
    acc=[x[1] for x in sorted(percore[P])]
    m=np.mean(acc)
    a.bar(range(len(acc)),acc,width=1.0 if P>8 else 0.8,color="C0")
    a.axhline(m,color="C3",lw=1.2)
    I=(max(acc)-m)/m
    a.set_title(f"$P={P}$,  $I_{{acc}}={I:.3f}$")
    a.set_xlabel("rank"); a.set_ylabel("accepted moves" if P==8 else "")
fig.tight_layout(); fig.savefig("fig5_load.png")

print("figures written")
for p,t,s,e,k in zip(Ps,tm,S,E,KF):
    print(f"  P={p:4d}  t/sweep={t:.6f}  S={s:6.2f}  eff={e:5.1f}%  KF={k:.4f}")
print(f"  final E/N: serial {ser[0][-1][1]:.6f}  " +
      "  ".join(f"P{P} {par[P][-1][1]:.6f}" for P in (8,64,512)))
