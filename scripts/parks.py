from common import *
p=pd.read_csv(data/'parks_100_national_registry.csv').set_index('park_id')
q=pd.read_csv(data/'park_ring_panel_2017_2025.csv')
assert len(p)==100 and p.index.is_unique and len(q)==5400
assert q.open_year.eq(q.park_id.map(p.open_year)).all() and (q.year-q.open_year).eq(q.event_time).all()
r0,r1,r2,r3,c='R0_Footprint R1_0_300m R2_300_600m R3_600_1000m C_1500_3000m'.split()
lst='summer_lst_c'
v='viirs_ntl_rad'
def mat(r,k=lst):
    return q[q.ring_id==r].pivot(index='park_id',columns='year',values=k).loc[p.index]
pre=mat(c).columns.to_numpy()[None,:]<p.open_year.to_numpy()[:,None]
def before(x):return x.where(pre).mean(axis=1)
def delta(x):return x.where(~pre).mean(axis=1)-before(x)
a=p['city_id city_en qinling_region archetype_6 open_calendar_year open_year urban_morphology rail_hierarchy is_new_town_or_satellite'.split()].copy()
diff=mat(r1)-mat(c)
light=sum(mat(r,v)-mat(c,v) for r in [r1,r2,r3])/3
a['pre_lst_r1_c']=before(mat(r1))
a['pre_lst_ctrl_c']=before(mat(c))
a['pre_r1_minus_ctrl_lst_c']=before(diff)
a['lst_valid_frac_mean']=mat(r1,'lst_valid_frac').mean(axis=1)
a['lst_valid_years_r1']=mat(r1).count(axis=1)
a['lst_missing_years_r1']=mat(r1).isna().sum(axis=1)
a['pre_viirs_r123_excess']=before(light)
a['viirs_2017_r123_excess']=light[2017]
a['post_pre_d_viirs_r123']=change=delta(light)
groups={'Pre-opening median':before(light),'2017 median':light[2017],'Published strict':change,'Published median':change}
cuts={k:.5 if k=='Published strict' else x.median() for k,x in groups.items()}
low={k:x.le(cuts[k]) for k,x in groups.items()}
for col,m in zip(['pre_median_group','pre2017_median_group','published_strict_group','published_median_group'],low.values()):
    a[col]=np.where(m,'Low','High')
base_low=low['Pre-opening median']
a['switched_pre_vs_strict']=sw=base_low!=low['Published strict']
a['switched_pre_vs_pub_median']=sm=base_low!=low['Published median']
a['r1_lst_post_minus_pre_c']=y=delta(diff)
a['r0_lst_post_minus_pre_c']=delta(mat(r0)-mat(c))
assert a.notna().all().all() and (sw.sum(),sm.sum())==(52,54)
# Independent long-form computation, aggregating rings before subtracting the control.
l=q.pivot(index=['park_id','event_time'],columns='ring_id',values=v)
b=(l[[r1,r2,r3]].mean(axis=1)-l[c]).unstack().reindex(p.index)
err=(change-(b.loc[:,0:].mean(axis=1)-b.loc[:, :-1].mean(axis=1))).abs().max()
def infer(x,m=None):
    if m is None:
        est=x.mean()
        s=(x-est)/len(x)
    else:
        m=m.loc[x.index]
        lo,hi=x[m],x[~m]
        if min(len(lo),len(hi))==0: return (np.nan,)*5
        est=lo.mean()-hi.mean()
        if min(len(lo),len(hi))<2: return (est,)+(np.nan,)*4
        s=pd.concat([(lo-lo.mean())/len(lo),-(hi-hi.mean())/len(hi)])
    u=s.groupby(p.city_id).sum()
    g=len(u)
    se=np.sqrt(g/(g-1)*u.dot(u)) if g>1 else np.nan
    t=stats.t.ppf(.975,g-1)
    return est,se,est-t*se,est+t*se,2*stats.t.sf(abs(est/se),g-1) if se>0 else np.nan
save(a.reset_index(),0)
ev=diff.copy()
ev.columns=ev.columns.astype(int)
ev=pd.DataFrame({i:ev.where(ev.columns.to_numpy()[None,:]-p.open_year.to_numpy()[:,None]==i).mean(axis=1) for i in range(-5,6)})
def balanced(stop):return (~sw)&ev.loc[:,-2:stop].notna().all(axis=1)
core=p.urban_morphology.eq('Mature_Urban_Core')
hub=p.rail_hierarchy.ne('Metro_Rail_Satellites_and_OuterLines')
clean=core&p.is_new_town_or_satellite.eq(0)
assert clean.equals(core&hub)
scopes={'All':y.notna(),'Qinling_South':p.qinling_region.eq('Qinling_South'),'Qinling_North':p.qinling_region.eq('Qinling_North')}
def step(k,name,mask,prev,scope,support=None):
    keep=mask&scopes[scope]
    gone=prev&~mask&scopes[scope]
    x=y[keep]
    n=len(x)
    g=p.city_id[keep].nunique()
    e,se,l,h,pv=infer(x)
    d,ds,dl,dh,dp=infer(x,base_low)
    leads={};means=[];single=np.nan
    for i in ev:
        raw=ev.loc[keep,i]
        pair=(raw-ev.loc[keep,-1]).dropna()
        mu=pair.mean()
        if i< -1 and pair.groupby(p.city_id).ngroups>=2:
            leads[i]=((pair-mu)/len(pair)).reindex(x.index,fill_value=0)
            means.append(mu)
            if i==-2:single=infer(pair)[4]
        if support is not None:
            support.append(dict(step=k,step_name=name,scope=scope,event_year=i,n_parks=n,n_valid_parks=raw.count(),n_paired_vs_minus1=len(pair),n_paired_cities=pair.groupby(p.city_id).ngroups,mean_vs_minus1_c=mu))
    u=pd.DataFrame(leads).groupby(p.city_id).sum().to_numpy()
    V=u.T@u*g/(g-1)
    rank=np.linalg.matrix_rank(V) if len(means) else 0
    w=means@np.linalg.solve(V,means) if rank==len(means)>0 else np.nan
    return dict(step=k,step_name=name,scope=scope,n_parks=n,n_cities=g,n_exited_vs_prev_step=gone.sum(),
        exited_mean_pre_lst_r1_c=a.pre_lst_r1_c[gone].mean(),retained_mean_pre_lst_r1_c=a.pre_lst_r1_c[keep].mean(),
        r1_cooling_est_c=e,city_se=se,ci95_low=l,ci95_high=h,city_p=pv,ci95_spans_zero=l<=0<=h,
        n_pre_low=base_low[keep].sum(),n_pre_high=(~base_low[keep]).sum(),pre_low_minus_high_est_c=d,pre_low_minus_high_city_se=ds,
        pre_low_minus_high_ci95_low=dl,pre_low_minus_high_ci95_high=dh,pre_low_minus_high_city_p=dp,pre_low_minus_high_ci95_spans_zero=(dl<=0<=dh if np.isfinite(dl) else None),contrast_status="ok" if np.isfinite(dl) else "insufficient stratum support",
        pretrend_joint_wald_p=stats.chi2.sf(w,len(means)),pretrend_e_minus2_p=single,pretrend_leads=','.join(map(str,leads)),pretrend_rank=rank,
        pretrend_warning='singular' if rank<len(means) else 'few cities' if g<10 else '',MDE_80_c=sum(stats.t.ppf([.975,.80],g-1))*se)
rows=[];support=[]
for scope in scopes:
    prev=y.notna()
    for k,(name,mask) in enumerate([('All_100',prev),('Stable_PrePost_Stratum',~sw),('Balanced_Event_Window',balanced(1)),('No_Concurrent_NewTown_Rail',balanced(1)&clean)]):
        rows.append(step(k,name,mask,prev,scope,support))
        prev=mask
save(rows,1);save(support,2)
