from common import *
p=market()

c,a,v,n='local_cool_post_c delta_ae64_eco_z vhr1m_cov_z s2_ndvi_post'.split()
ct='ghsl_built_h_m wc_built_frac delta_viirs delta_ghsl_built_frac dem_slope_deg near_narrow_vec_250m narrow_vec_x_turbidity'.split()
fe=['city_id','district_code']
s=p[(p.asset_class=='Residential_Sale')&p.strict].copy()
assert len(s)==1417
s['heat']=s.groupby('city_id').lst_summer_post_c.transform('mean')
s['group']=pd.qcut(s.heat,3,labels=False)
s=s.dropna(subset=[c,a,v,n,'log_price'])
assert len(s)==1389 and s.ln_area.isna().sum()==604
composition=s.groupby('source_channel').agg(records=('log_price','size'),area_present=('ln_area','count'),district_present=('district_code','count')).reset_index()
save(composition,'resale_sources')
assert (s.ln_area.isna()==s.source_channel.eq('v1_unified_frozen_sale')).all()
rows=[]; tests=[]
for j,x in s.groupby('group'):
    for term in [c,a,v,n]:
        r=ols(x,[term],ct,fe)[0]
        if term==n:r.update(metric(r['beta'],r['se'],unit=x[n].std()))
        rows.append(dict(group=j,cities=x.city_id.nunique(),mean=x.heat.mean(),**r))
save(rows,'thermal')
save([dict(eligible=len(s),missing_district=s.district_code.isna().sum(),missing_area=s.ln_area.isna().sum(),crown_sd=s[v].std(),embedding_sd=s[a].std(),verified_leases=p.loc[p.asset_class.eq('Residential_Rent')&p.city_en.eq('Hangzhou'),'verified'].sum())],'exposure_summary')
for t in [a,v]:
    XX=[];Y=[];G=[];offset=[]
    for j,x in s.groupby('group'):
        X=matrix(x,[c,t],ct,fe)
        Q,R,piv=linalg.qr(X[:,2:],pivoting=True,mode='economic')
        X=np.column_stack([X[:,:2],Q[:,:np.linalg.matrix_rank(R)]])
        y=x.log_price.values
        g=cluster(x,'city_id')
        b,V=estimate(X,y,g)
        w=np.array([-1.,1.])
        tests.append(dict(proxy=t,contrast='gap'+str(j),cooling=b[0],proxy_slope=b[1],G=g.nunique(),**metric(w@b[:2],(w@V[:2,:2]@w)**.5,g.nunique()-1)))
        offset.append(sum(m.shape[1] for m in XX))
        XX.append(X);Y.extend(y);G.extend(g)
    b,V=estimate(linalg.block_diag(*XX),np.array(Y),G)
    for name,w in [('gap shift',[-1,1]),('proxy shift',[0,1]),('cooling shift',[1,0])]:
        z=np.zeros(len(b));z[:2]=-np.array(w);z[offset[-1]:offset[-1]+2]=w
        tests.append(dict(proxy=t,contrast=name,G=len(set(G)),**metric(z@b,(z@V@z)**.5,len(set(G))-1)))
save(tests,'contrasts')
# Absorb the same controls once for all candidate splits.
X=matrix(s,[],ct,fe)
Y=s.log_price.values
cuts=np.unique(np.round(np.quantile(s.heat.unique(),np.linspace(.2,.8,15)),2))
Z=np.column_stack([Y,s[c],s[c].values[:,None]*(s.heat.values[:,None]>=cuts)])
Z-=X@np.linalg.lstsq(X,Z,rcond=None)[0]
grid=[]
for i,tau in enumerate(cuts):
    W=np.column_stack([Z[:,1]-Z[:,2+i],Z[:,2+i]])
    b=np.linalg.lstsq(W,Z[:,0],rcond=None)[0]
    grid.append(dict(cut=tau,rss=np.sum((Z[:,0]-W@b)**2),below=b[0],above=b[1]))
save(grid,'threshold')
print(pd.DataFrame(rows).round(6).to_string(index=False))
print(pd.DataFrame(tests).iloc[:,:9].round(6).to_string(index=False))
print(min(grid,key=lambda r:r['rss']))
land=[]
for name,sub,strict in [('Commercial','Commercial_Land',False),('Industrial','Industrial_Land',True),('Industrial','Industrial_Land',False)]:
    x=p[(p.sub_asset_type==sub)&(p.strict| (not strict))].copy()
    terms=[c,'vhr1m_cov_pct',n,a,'s1_vh_vv_diff_db']
    controls=['ln_area','ln_viirs','ghsl_built_h_m']
    for z in terms[1:4]:x[z]=(x[z]-x[z].mean())/x[z].std()
    for predictors in [[c],[terms[-1]],*[ [c,z] for z in terms[1:4] ],terms[:4]]:
        for r in ols(x,predictors,controls,[]):
            if r['term']==c and len(predictors)==2:continue
            r.update(metric(r['beta'],r['se'],r['G']-1))
            land.append(dict(asset=name,spec='Joint' if len(predictors)==4 else 'Solo',**r))
x=p[p.strict & p.sub_asset_type.eq('Industrial_Land')]
for terms in [[c,a],[c],[a],['s1_vh_vv_diff_db']]:
    for r in ols(x,terms,ct[:2]+ct[4:]+['ln_area','ln_viirs'],['city_id','market_type','price_unit','sub_asset_type'],mincov=.60):
        land.append(dict(asset='Industrial',spec='Original'+str(len(terms)),**r))
save(land,'land')
print(pd.DataFrame(land).tail().round(6).to_string(index=False))

