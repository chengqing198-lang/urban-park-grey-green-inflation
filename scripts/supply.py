from parks import *
from proximity import proximity,residual_decomposition
from hedonic_moments import multimarket
from analysis_common import design_matrix
save(multimarket(),'windows')
post=diff.where(~pre).mean(axis=1)
def summarize(name,z):
    b,s,l,h,pv=infer(z.dropna())
    return dict(spec=name,n=z.count(),estimate=b,se=s,low=l,high=h,p=pv)
cal=[summarize('All',y),summarize('Last',post-ev[-1]),summarize('Skip 2022',delta(diff.mask(diff.columns.to_numpy()[None,:].repeat(len(p),0)==2022)))]
z=mat(r1,'s2_ndvi')-mat(c,'s2_ndvi')
cal.append(dict(spec='Centered S2 point',n=delta(z-z.mean()).count(),estimate=delta(z-z.mean()).mean()))
long=diff.stack().dropna().rename('value').reset_index()
long['post']=(long.year>=long.park_id.map(p.open_year)).astype(float)
base=matrix(long,[],[],['park_id','year'])
Z=long[['value','post']].values
yy,xx=(Z-base@np.linalg.lstsq(base,Z,rcond=None)[0]).T
beta=xx@yy/(xx@xx)
scores=pd.Series(xx*(yy-beta*xx)/(xx@xx)).groupby(long.park_id).sum().groupby(p.city_id).sum()
g=len(scores);se=np.sqrt(scores@scores*g/(g-1));w=stats.t.ppf(.975,g-1)*se
cal.append(dict(spec='FE',n=len(p),estimate=beta,se=se,low=beta-w,high=beta+w,p=2*stats.t.sf(abs(beta/se),g-1)))
save(cal,'calendar')
save([summarize(str(e),ev[e]-ev[-1]) for e in ev if e!=-1],'dynamic')
core36=p.in_11city_core_benchmark.astype(bool)
splits=[]
for scope,mask in [('All',y.notna()),('Core',core36),('South',scopes['Qinling_South']),('Canals',p.archetype_6.eq('A2_Jiangnan_EastCoast_Canal'))]:
 for name,m in low.items():
    e,s,l,h,pv=infer(y[mask],m)
    splits.append(dict(scope=scope,rule=name,cut=cuts[name],switch=((m!=base_low)&mask).sum(),nL=(mask&m).sum(),nH=(mask&~m).sum(),L=y[mask&m].mean(),H=y[mask&~m].mean(),difference=e,se=s,low=l,high=h,p=pv))
save(splits,'splits')
f=load('deidentified_park_housing_cohorts')
b=f[f.cohort.eq('All61_Benchmark')].copy()
bb=[]
for region in ['All','Qinling_North','Qinling_South']:
 for market_type in ['resale','rent']:
    for rule,m in low.items():
        for state in [True,False]:
            x=b[(b.market_type==market_type)&((b.qinling_region==region)|(region=='All'))&b.nearest_park_id.map(m).eq(state)]
            bb.append(proximity(x,market_type,'log_price',['city_fe'],rule,'Low' if state else 'High',region))
save(bb,'proximity')
decomp=[]
for name,x,fe in [('Nine nodes',f[f.cohort.eq('TenCity_Core36_Benchmark')],['city_fe','district_fe']),('National',b[b.market_type.eq('resale')],['city_fe'])]:
 for label,eco in [('Full',['d_ndvi_ring','d_lst_ring','d_ae64_ring']),('Physical',['d_ndvi_ring','d_lst_ring']),('LST',['d_lst_ring'])]:
    cols=['log_price','within_1000m','d_viirs_ring','built_height_m','built_cover_frac',*eco]
    z=x.dropna(subset=cols+fe+['ring_1000_1500m'])
    sh,fu,items=residual_decomposition(design_matrix(z,['ring_1000_1500m'],fe).values,z[cols].values)
    np.testing.assert_allclose(items.sum(),sh-fu)
    decomp.append(dict(sample=name,block=label,n=len(z),cities=z.city_fe.nunique(),short=sh,full=fu,total=sh-fu,renewal=sum(items[:3]),environment=sum(items[3:]),share=100*sum(items[3:])/(sh-fu)))
save(decomp,'decomposition')
m=market()
valid=m[m.price_valid_for_hedonic&m.log_price.notna()&m.local_cool_post_c.notna()]
ds=[]
for name,x in [('All',m),('Priced',valid),('Resale',valid[(valid.asset_class=='Residential_Sale')&valid.strict]),('Rent',valid[valid.asset_class=='Residential_Rent'])]:
    z=x.dropna(subset=['dist_pure_eco_park_m']).copy()
    z['pos']=z.delta_viirs.clip(lower=0)
    X=matrix(z,[],'delta_viirs pos delta_ghsl_built_frac delta_ghsl_nres_frac ghsl_built_h_m'.split(),['city_id','asset_class','price_unit','terrain_morphology'])
    d=z.dist_pure_eco_park_m
    dose=np.exp(-d/300)
    ss=((dose-X@np.linalg.lstsq(X,dose,rcond=None)[0])**2).groupby(z.city_en).sum()
    ds.append(dict(scope=name,n=len(x),sheds=x.metro_cluster.nunique(),observed=len(z),nearest=d.min(),under300=(d<300).sum(),Hangzhou=z.city_en.eq('Hangzhou').sum(),top=ss.idxmax(),share=ss.max()/ss.sum()))
save(ds,'distance')
print(pd.DataFrame(cal),pd.DataFrame(decomp),pd.DataFrame(ds),sep='\n')
