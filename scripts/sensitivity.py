"""Conditional projection at fixed floor area and median prices."""
from supply import core36,y,p,low,valid
from common import *
rows=[];scores=[];prices=[];slopes=[]
for asset in ['Residential_Sale','Residential_Rent']:
    z=valid[(valid.asset_class==asset)&valid.strict]
    X=matrix(z,['local_cool_post_c','vhr1m_cov_pct','s2_ndvi_post','delta_ae64_eco_z'],['ln_viirs','ghsl_built_h_m'],['city_id'])
    Y=z.log_price.values
    inv=np.linalg.pinv(X)
    b=inv@Y
    s=pd.Series(inv[0]*(Y-X@b),index=z.city_id).groupby(level=0).sum()
    scores.append(s*np.sqrt(len(s)/(len(s)-1)*(len(z)-1)/(len(z)-X.shape[1])))
    prices.append(np.median(np.exp(Y)))
    slopes.append(b[0])
    rows.append(dict(asset=asset,n=len(z),slope=b[0],se=np.linalg.norm(scores[-1]),median=prices[-1],area=91383))
save(rows,'calibration')
labels=['Zero','National','Pre low','Pre high','Post low','Post high']
means=[0.,y.mean()]
for key in ['Pre-opening median','Published strict']:
    for j in [True,False]: means.append(y[core36&(low[key]==j)].mean())
for x in [y]+[y[core36&(low[k]==j)] for k in ['Pre-opening median','Published strict'] for j in [True,False]]:
    s=((x-x.mean())/len(x)).groupby(p.city_id).sum()
    scores.append(s*np.sqrt(len(s)/(len(s)-1)))
names=['Sale','Rent',*labels[1:]]
U=pd.concat(scores,axis=1).fillna(0).values
V=U.T@U
pd.DataFrame(V,index=names,columns=names).to_csv(T/'covariance.csv')
draw=np.random.default_rng(330140).standard_normal((2000,len(U)))@U+np.r_[slopes,means[1:]]
summary=[];draws={}
for j,name in enumerate(['Stock','Annual rent']):
    scale=91383*prices[j]*(12 if j else 1)/1e6
    point=scale*np.expm1(-slopes[j]*np.array(means))
    sims=scale*np.expm1(-draw[:,j,None]*np.column_stack([np.zeros(len(draw)),draw[:,2:]]))
    for k,label in enumerate(labels+['Pre high minus low','Post high minus low']):
        if k<6: value,sim=point[k],sims[:,k]
        else:
            i=3+2*(k-6)
            value,sim=point[i]-point[i-1],sims[:,i]-sims[:,i-1]
        l,h=np.quantile(sim,[.025,.975])
        draws[name+' '+label]=sim
        summary.append(dict(account=name,scenario=label,temperature=means[k] if k<6 else np.nan,value=value,low=l,high=h))
save(summary,'scenarios')
save(draws,'draws')
print(pd.DataFrame(summary).round(4))
