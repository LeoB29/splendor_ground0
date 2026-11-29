# Planning only (20 Nov 2026): model-free Gaussian simulation behind the live4096 brief.
# Uses the six-world checker's OBF constant 2.18 (no Student/skew guards). Not the qualified checker.
# Run: python -B docs/engineering/splendorust_live4096_planning_sim_20261120.py
# Model-free Gaussian planning for a group-sequential paired test (pairs of seat-swapped games).
import numpy as np
from scipy.stats import norm
rng=np.random.default_rng(20261120)
LOOK_PAIRS=np.arange(200,1801,200)          # looks every 400 games, max 3,600 games
K=len(LOOK_PAIRS);t=LOOK_PAIRS/LOOK_PAIRS[-1]
def elo_to_p(e):return 1/(1+10**(-e/400))
def sim_paths(mu,var,n=200000):
    inc=np.diff(np.concatenate([[0],LOOK_PAIRS]))
    s=np.cumsum(rng.normal(mu*inc[None,:],np.sqrt(var*inc)[None,:],size=(n,K)),axis=1)
    z=(s/LOOK_PAIRS-.5)/np.sqrt(var/LOOK_PAIRS)
    return z
# O'Brien-Fleming constant for one-sided 2.5% with these looks (efficacy only)
z0=sim_paths(.5,.1151,400000)
lo,hi=1.5,3.0
for _ in range(40):
    C=(lo+hi)/2;b=C/np.sqrt(t)
    a=(z0>=b).any(axis=1).mean()
    lo,hi=(lo,C) if a<.025 else (C,hi)
C=2.18;b=C/np.sqrt(t);print('OBF constant %.4f; boundaries'%C,np.round(b,3))
print('null crossing (efficacy only) %.4f'%(z0>=b).any(axis=1).mean())
target=elo_to_p(17)
def run(mu,var,futility=True,cp_floor=.10,from_look=1,n=200000):
    z=sim_paths(mu,var,n);stop=np.full(n,K-1);win=np.zeros(n,bool);fut=np.zeros(n,bool);done=np.zeros(n,bool)
    sd_total=np.sqrt(var/LOOK_PAIRS[-1])
    for k in range(K):
        nk=LOOK_PAIRS[k];est=.5+z[:,k]*np.sqrt(var/nk)
        cross=(~done)&(z[:,k]>=b[k]);win|=cross;stop[cross]=k;done|=cross
        if futility and k>=from_look and k<K-1:
            # conditional power of crossing the FINAL boundary under the planning alternative
            rem=LOOK_PAIRS[-1]-nk
            s_now=(est-.5)*nk
            need=b[-1]*np.sqrt(var*LOOK_PAIRS[-1])-s_now
            cp=1-norm.cdf((need-(target-.5)*rem)/np.sqrt(var*rem))
            f=(~done)&(cp<cp_floor);fut|=f;stop[f]=k;done|=f
    games=2*LOOK_PAIRS[stop]
    return win.mean(),fut.mean(),games.mean(),np.percentile(games,[25,50,75])
for var in (.1151,.125):
    print('--- pair variance',var)
    for e in (0,10,17,25,35):
        p=elo_to_p(e);w,f,g,q=run(p,var)
        print('Elo %+3d score %.4f  P(prove better) %.3f  P(futility stop) %.3f  mean games %4.0f  quartiles %s'%(e,p,w,f,g,q))
