from common import *
p=market()
h=load('deidentified_park_housing_cohorts')
v,n,a,d='vhr1m_cov_pct s2_ndvi_post ae64_eco_eff_nb250_z delta_ae64_eco_z'.split()
E=[v,n,a,d]
C='ln_area ln_viirs ghsl_built_h_m local_cool_post_c'.split()
valid=p.price_valid_for_hedonic
assert (~valid).equals(p.asset_class.eq('Hospitality')) and (~valid).sum()==390
classes={'Hangzhou_Rent':(p.city_en=='Hangzhou')&(p.asset_class=='Residential_Rent'),'National_Rent':p.asset_class=='Residential_Rent','National_Resale':p.asset_class=='Residential_Sale'}
for t in ['Residential_Land','Commercial_Land','Industrial_Land']:classes[t]=p.sub_asset_type.eq(t)&p.city_en.eq('Beijing')
for t in ['Retail','Office']:classes[t]=p.asset_class.eq(t)
def pct(x):return 100*np.expm1(x)
def fit(X,y,group,extra):
    N,K=X.shape
    assert np.linalg.matrix_rank(X)==K<N
    pinv=np.linalg.pinv(X)
    beta=pinv@y
    U=pd.DataFrame(pinv.T*(y-X@beta)[:,None]).groupby(group.to_numpy()).sum().to_numpy()
    g=len(U)
    se=np.sqrt(np.sum(U**2,axis=0)*g/(g-1)*(N-1)/(N-K-extra))
    return beta,se
def models(x,name,spec,controls,fes,cluster,outcome,exps,joint,n_start):
    # Preserve the supplied-column CR1 correction even for constant missing flags.
    extra=sum(x[c].nunique()==1 for c in controls) if cluster=="spatial_block_2km" else 0
    ct=[c for c in controls if x[c].nunique()>1]
    fe=[c for c in fes if x[c].nunique()>1]
    f=np.column_stack([np.ones(len(x))]+[pd.get_dummies(x[c],drop_first=True,dtype=float).to_numpy() for c in fe])
    base=np.column_stack([f,x[ct].to_numpy(float)])
    y=x[outcome].to_numpy(float)
    g=x[cluster].nunique()
    if g<5 or x[cluster].isna().any():raise ValueError('Insufficient clusters')
    t=stats.t.ppf(.975,g-1)
    common=dict(asset=name,specification=spec,outcome=outcome,n_source=n_start,n_obs=len(x),n_cities=x.city_id.nunique() if 'city_id' in x else 1,
        cluster=cluster,n_clusters=g,controls='|'.join(ct),fixed_effects='|'.join(fe) or 'intercept',status='ESTIMATED',sample_sha256=hashlib.sha256('|'.join(sorted(x.anon_obs_id)).encode()).hexdigest())
    result=[]
    for cols in [[e] for e in exps]+[joint]:
        X=x[cols].to_numpy(float)
        sd=X.std(0,ddof=1)
        within=(X-f@np.linalg.lstsq(f,X,rcond=None)[0]).std(0,ddof=1)
        resid=(X-base@np.linalg.lstsq(base,X,rcond=None)[0]).std(0,ddof=1)
        raw=np.column_stack([X,base])
        bz,sz=fit(np.column_stack([(X-X.mean(0))/sd,base]),y,x[cluster],extra)
        b,se=fit(raw,y,x[cluster],extra)
        np.testing.assert_allclose([bz[:len(cols)],sz[:len(cols)]],[b[:len(cols)]*sd,se[:len(cols)]*sd],atol=1e-9,rtol=1e-9)
        for i,e in enumerate(cols):
            lo,hi=b[i]-t*se[i],b[i]+t*se[i]
            pv=2*stats.t.sf(abs(b[i]/se[i]),g-1)
            result.append(dict(**common,model='Solo' if len(cols)==1 else 'Joint',exposure=e,raw_sd=sd[i],within_fe_residual_sd=within[i],variance_scale_ratio=within[i]/sd[i],
                variance_ratio_squared=(within[i]/sd[i])**2,within_controls_fe_sd=resid[i],residual_df=len(x)-raw.shape[1]-extra,
                beta=b[i],se_cluster=se[i],ci95_low=lo,ci95_high=hi,p_cluster=pv,ci95_spans_zero=lo<=0<=hi,beta_1sd=bz[i],se_cluster_1sd=sz[i],
                ci95_low_1sd=lo*sd[i],ci95_high_1sd=hi*sd[i],pct_per_within_sample_1sd=pct(bz[i]),pct_1sd_ci95_low=pct(lo*sd[i]),pct_1sd_ci95_high=pct(hi*sd[i]),
                pct_per_10pp_vhr_cover=pct(10*b[i]) if e==v else None,pct_per_0p10_ndvi=pct(.1*b[i]) if e==n else None,
                pct_fixed_ci95_low=pct(lo*(10 if e==v else .1)) if e in [v,n] else None,pct_fixed_ci95_high=pct(hi*(10 if e==v else .1)) if e in [v,n] else None))
    for z in result:
        for label,ref in [('vs_solo',next(r for r in result if r['exposure']==z['exposure'])),('vs_first_solo',result[0])]:
            same=np.sign(z['beta'])==np.sign(ref['beta'])
            z['sign_survives_'+label]=same
            z['significance_survives_'+label]=same and max(z['p_cluster'],ref['p_cluster'])<.05
            z['significance_status_same_'+label]=(z['p_cluster']<.05)==(ref['p_cluster']<.05)
    return result
rows=[];flow={}
for k,mask in classes.items():
    x=p[valid&mask&p.sub_asset_type.ne('District_Bench_Sale')].replace([np.inf,-np.inf],np.nan)
    flow[k]=dict(source=len(x),missing=x[C+E+['log_price']].isna().sum().to_dict())
    variants=[('Complete_case',C,['city_id'])]
    if x.ln_area.isna().all():variants=[('Area_unavailable',C[1:],['city_id'])]
    elif x.ln_area.isna().any():variants.append(('No_area_sensitivity',C[1:],['city_id']))
    if k=='Retail':
        variants.extend([('Price_unit_FE',C,['city_id','price_unit']),('Price_unit_FE_no_area',C[1:],['city_id','price_unit'])])
    for spec,ct,fe in variants:
        z=x.dropna(subset=E+ct+['log_price','spatial_fold_fe']+fe)
        rows+=models(z,k,spec,ct,fe,'spatial_fold_fe','log_price',E,[v,n,d],len(x))
        if k in ['Retail','National_Resale'] and 'ln_area' in ct:
            rows+=models(z,k,spec+'_omit_area_same_rows',C[1:],fe,'spatial_fold_fe','log_price',E,[v,n,d],len(x))
rows.append(dict(asset='Hospitality',n_obs=390,n_source=390,n_cities=p[~valid].city_id.nunique(),status='NON_HEDONIC_SITING_ONLY',specification='Excluded',price_valid_for_hedonic=False))
for r in rows[:-1]:r.update(price_valid_for_hedonic=True)
for r in rows:
    r['figure_sample']=r['specification'] in (['Price_unit_FE_no_area'] if r['asset']=='Retail' else ['Complete_case','Area_unavailable'])
    r['mixed_price_units_unadjusted']=r['asset']=='Retail' and 'price_unit' not in r['fixed_effects']
    r['panel_c']=r['figure_sample'] and r['asset']!='Office' and r.get('exposure') in [v,n,d]
    r['panel_d']=r['figure_sample'] and r.get('exposure')==v and r.get('model')=='Solo'
save(rows,3)
ld=[]
x=h[h.cohort.eq('Hangzhou_Panel')]
ex='d_ndvi_ring d_lst_ring d_ae64_ring'.split()
ct='within_1000m ring_1000_1500m d_viirs_ring metro_access cbd_access'.split()
for outcome,key in [('delta_log_sale_2019_2026','sale_balanced'),('log_rent_to_2019_price','rent_crosscheck')]:
    for spec,mask in [('Outcome_available',x[key].eq(1)),('Paired_both',x.sale_balanced.eq(1)&x.rent_crosscheck.eq(1))]:
        z=x[mask].dropna(subset=ct+ex+[outcome,'district_fe'])
        ld+=models(z,'Hangzhou_Panel',spec,ct,['district_fe'],'district_fe',outcome,ex,ex,mask.sum())
for r in ld:
    other=next(b for b in ld if b['outcome']!=r['outcome'] and all(b[k]==r[k] for k in ['specification','exposure','model']))
    r['same_sign_across_outcomes']=other['beta']*r['beta']>0
    r['both_significant_same_sign']=r['same_sign_across_outcomes'] and max(other['p_cluster'],r['p_cluster'])<.05
save(ld,4)
