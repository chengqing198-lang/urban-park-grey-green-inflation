from pathlib import Path
import sys,os,json,hashlib
import numpy as np
import pandas as pd
from scipy import stats,linalg
ROOT=Path(__file__).resolve().parents[1]
data=ROOT/'data'
T=ROOT/'outputs/tables'
T.mkdir(exist_ok=True,parents=True)
files=['switches','selection','events','markets','paired','blocks']
def save(x,i):
    pd.DataFrame(x).to_csv(T/((files[i] if isinstance(i,int) else i)+'.csv'),index=False)
def load(f):return pd.read_csv(data/(f+'.csv'),float_precision='round_trip')
def market():return load('deidentified_multimarket_hedonics').merge(load('attributes'),on='anon_obs_id',validate='1:1')
def cluster(x,k):
    if k not in x:raise KeyError(k)
    if x[k].isna().any() or x[k].nunique()<5:raise ValueError('Insufficient cluster support')
    return x[k]
def matrix(x,terms,controls,fe,mincov=.65):
    parts=[x[terms].to_numpy(float),np.ones((len(x),1))]
    for c in controls:
        s=x[c]
        if s.notna().mean()>=mincov and s.std()>1e-9:parts.append(s.fillna(s.median()).to_numpy(float)[:,None])
    for c in fe:parts.append(pd.get_dummies(x[c],drop_first=True,dtype=float).values)
    return np.column_stack(parts)
def estimate(X,y,g):
    inv=np.linalg.pinv(X)
    b=inv@y
    score=pd.DataFrame(inv.T*(y-X@b)[:,None]).groupby(np.asarray(g)).sum().values
    G=len(score)
    V=score.T@score*G/(G-1)*(len(X)-1)/(len(X)-X.shape[1])
    return b,V
def metric(b,se,df=np.inf,unit=1):
    dist=stats.norm if np.isinf(df) else stats.t(df)
    lo,hi=b+np.array([-1,1])*(1.96 if np.isinf(df) else dist.ppf(.975))*se
    val,l,h=100*np.expm1(np.array([b,lo,hi])*unit)
    return dict(beta=b,se=se,p=2*dist.sf(abs(b/se)),unit=unit,pct=val,low=l,high=h)
def ols(x,terms,controls,fe,cl='spatial_fold_fe',y='log_price',mincov=.65):
    g=cluster(x,cl)
    X=matrix(x,terms,controls,fe,mincov)
    b,V=estimate(X,x[y].to_numpy(float),g)
    return [dict(term=t,n=len(x),G=g.nunique(),**metric(b[i],V[i,i]**.5)) for i,t in enumerate(terms)]
