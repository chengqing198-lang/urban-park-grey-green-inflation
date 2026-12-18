"""Format the complete set of published numeric table cells from regenerated CSVs."""
from common import *
out=ROOT/'outputs/printed_tables'
out.mkdir(exist_ok=True,parents=True)
captions={}
def tab(i,cap,head,rows):
    name='Table_'+str(i)
    captions[name]=cap
    pd.DataFrame(rows,columns=head.split('|')).to_csv(out/(name+'.csv'),index=False)

def read(f):return pd.read_csv(T/(f+'.csv'))
def f(x,d=2):return (f'{x:+.{d}f}' if abs(x)>.5*10**-d else f'{0:.{d}f}').replace('-','−')
def pv(x):return '<0.0001' if x<.0001 else f'{x:.5f}' if x<.01 else f'{x:.4f}'
def ci(l,u,d=2):return '['+f(l,d)+', '+f(u,d)+']'
ther=read('thermal')
tests=read('contrasts')
blocks=read('blocks')
mm=read('markets')
land=read('land')
ld=read('paired')
sel=read('selection')
sp=read('splits')
de=read('decomposition')
sc=read('scenarios')
orig=read('original')
exp=['Crowns','NDVI','AE64']
def swap(x):
 return x[~x.exposure.eq('ae64_eco_eff_nb250_z')].reset_index(drop=True)
rents=[('Estates',blocks[:6]),('Units',blocks[6:12]),('Hangzhou',swap(mm[:7])),('All leases',swap(mm[7:14]))]
sales=[('Area',swap(mm[14:21])),('Same rows',swap(mm[21:28])),('Expanded',swap(mm[28:35]))]
def compact(group):
 return [[k,int(x.n_obs.iloc[0]),int(x.n_clusters.iloc[0]),*[f(v) for v in x.pct_per_within_sample_1sd]] for k,x in group]
def deep(group):
 return [[k,exp[i%3],f(x.iloc[i].pct_per_within_sample_1sd),ci(x.iloc[i].pct_1sd_ci95_low,x.iloc[i].pct_1sd_ci95_high),pv(x.iloc[i].p_cluster),f(x.iloc[i+3].pct_per_within_sample_1sd),ci(x.iloc[i+3].pct_1sd_ci95_low,x.iloc[i+3].pct_1sd_ci95_high),pv(x.iloc[i+3].p_cluster)] for k,x in group for i in range(3)]
head='Sample|N|Blocks|Crown|NDVI|AE64|Joint C|Joint N|Joint A'
full='Sample|Proxy|Solo|95% CI|p|Joint|95% CI|p'
tab(1,'Separate resale gradients (%) on identical observations within each heat group. Inference uses spatial cells. Table S1 gives all uncertainty estimates.','Heat group|Sales|Nodes|Cooling|AE64|Crowns|NDVI',[[k,int(x.n.iloc[0]),int(x.cities.iloc[0]),*[f(y,4) for y in x.pct]] for k,(_,x) in zip(['Coolest','Middle','Hottest'],ther.groupby('group'))])
tab(2,'Resales by area coverage. Each entry is a percentage change per sample SD. The last three columns include crowns, NDVI and AE64 together. The second row drops area on the same properties.',head,compact(sales))
tab(3,'Rental outcomes and joint exposure substitution (% per sample SD). The first two rows use 2 km blocks. The last two use spatial cells. Hangzhou leases are nested in the final row.',head,compact(rents))
tab('S1','Common-sample thermal regressions. SD increments for NDVI vary by group. Other increments are one reference unit. G counts spatial cells.','Group|Measure|N|G|Increment|Log slope|Change (%)|95% CI (%)|p',[[['Cool','Middle','Hot'][r.group],['Cooling','AE64','Crowns','NDVI'][i%4],r.n,r.G,round(r.unit,6),f(r.beta,6),f(r.pct,4),ci(r.low,r.high,3),pv(r.p)] for i,r in ther.iterrows()])
tab('S2','Joint city-cluster tests in log points. Gap means proxy minus cooling. Shift means hottest minus coolest. The two cooling shifts condition on different proxies.','Pair with cooling|Contrast|Cities|Estimate|SE|p',[[('AE64' if i<6 else 'Crowns'),['Cool gap','Middle gap','Hot gap','Gap shift','Proxy shift','Cooling shift'][i%6],r.G,f(r.beta,5),round(r.se,5),pv(r.p)] for i,r in tests.iterrows()])
tab('S3','Resale substitutions in percent. Same rows drops area without admitting further sales.',full,deep(sales))
tab('S4','Original crown scale with cooling in every regression. G counts 2 km blocks. The final specification in each cohort also includes AE64.','Sample|N|G|Other proxy|Log slope|SE|Change (%)|95% CI (%)|p',[[r.cohort,r.n,r.G,'None' if r.K==2 else 'AE64',f(r.beta,5),round(r.se,6),f(r.pct),ci(r.low,r.high),f'{r.p:.6f}'] for r in orig.itertuples() if r.term=='vhr1m_cov_z'])
tab('S5','Rent and additional resale substitutions (%). Hangzhou denotes the 391 multi-market leases. All leases includes that subset. Sales refers to the separate 598-sale sample.',full,deep(rents+[('Sales',blocks.iloc[12:18].reset_index(drop=True))]))
tab('S6','Paired Hangzhou outcomes. Changes per SD (%) with district-clustered t intervals. The second outcome is a rent-to-price comparison.','Outcome|Model|Exposure|N|Change (%)|95% CI|p',[[('Resale' if i<12 else 'Rent ratio'),r.model,['NDVI','LST','AE64'][i%3],r.n_obs,f(r.pct_per_within_sample_1sd,3),ci(r.pct_1sd_ci95_low,r.pct_1sd_ci95_high),pv(r.p_cluster)] for i,r in ld.query("specification=='Paired_both'").iterrows()])
for j,idx in enumerate([list(range(9))+list(range(27,32)),list(range(9,27))]):
 tab('S7'+'ab'[j],['Commercial auctions and the original industrial models. Original pair includes cooling and AE64. Normal inference applies to the original industrial rows.','Industrial auctions with common controls. Cooling uses degrees Celsius and SAR uses dB. The remaining increments are sample SDs.'][j],'Use|N|Cells|Fit|Term|Change (%)|95% CI|p',[[r.asset,r.n,r.G,{'Original1':'Original solo','Original2':'Original pair'}.get(r.spec,r.spec),{'local_cool_post_c':'Cooling','vhr1m_cov_pct':'Crowns','s2_ndvi_post':'NDVI','delta_ae64_eco_z':'AE64','s1_vh_vv_diff_db':'SAR'}[r.term],f(r.pct),ci(r.low,r.high),pv(r.p)] for r in land.iloc[idx].itertuples()])
tab('S8','Proximity decomposition. Total equals short minus full. The final column divides the environmental component by that signed difference.','Sample|Block|N|Short|Full|Total|Development|Environment|Share (%)',[[r.sample,r.block,r.n,*[f(v,5) for v in (r.short,r.full,r.total,r.renewal,r.environment)],f(r.share,1)] for r in de.itertuples()])
dyn=read('dynamic')
tab('S9','Adjacent LST relative to summer −1. Support counts refer to paired parks. The first treated summer is zero.','Summer|Parks|Change (°C)|SE|95% CI|p',[[r.spec,r.n,f(r.estimate,3),round(r.se,3),ci(r.low,r.high,3),pv(r.p)] for r in dyn.itertuples()])
rings=read('rings')
for j,label in enumerate(['Footprint','Adjacent ring']):
 for k,(start,end) in enumerate([(0,18),(18,30)]):
    tab('S'+str(10+j)+'ab'[k],label+[' temperature and greenness. LST is in °C. L89 and S2 denote Landsat and Sentinel-2 NDVI. Early and late refer to the first treated summer.',' nightlights and embedding changes. Lights use radiance units. AE measures distance from the 2017 embedding.'][k]+' G counts city score clusters. N counts parks with both periods for centered estimates.','Outcome|Specification|N|G|Estimate|City SE|City p|100 km SE',[[['LST','L89','S2','Lights','AE'][i%30//6],r.spec,int(r.n_pre_and_post if pd.notna(r.n_pre_and_post) else r.n),r.cities,f(r.estimate,5),round(r.city_se,5),pv(r.city_p),round(r.conley_se,5)] for i,r in rings.iloc[j*30+start:j*30+end].iterrows()])
tab('S12','Low minus high LST changes (°C). Switch counts compare membership against the baseline rule. Post denotes the fixed threshold. Median denotes median change.','Scope|Rule|Low/high|Switch|Low|High|Gap|95% CI|p',[[r.scope,['Pre','2017','Post','Median'][i%4],str(r.nL)+'/'+str(r.nH),r.switch,f(r.L,3),f(r.H,3),f(r.difference,3),ci(r.low,r.high,3),pv(r.p)] for i,r in sp.iterrows()])
tab('S13','Selection and precision. LST, change and minimum detectable change are in °C. Lead p refers to a joint Wald test. The final North interval is a mechanical diagnostic only.','Scope|Step|Parks|Cities|Pre LST|Change|95% CI|MDE|Lead p',[[r.scope.replace('Qinling_',''),r.step,r.n_parks,r.n_cities,round(r.retained_mean_pre_lst_r1_c,2),f(r.r1_cooling_est_c,3),ci(r.ci95_low,r.ci95_high,3),round(r.MDE_80_c,3),pv(r.pretrend_joint_wald_p) if pd.notna(r.pretrend_joint_wald_p) else 'Singular'] for r in sel.itertuples()])
ev=read('events')
tab('S14','Available parks by event summer. The archived event table also reports paired parks and cities at each date.','Region|Step|−5|−4|−3|−2|−1|0|1|2|3|4|5',[[k.replace('Qinling_',''),j,*x.n_valid_parks] for (k,j),x in ev.groupby(['scope','step'],sort=False)])
tab('S15','Distance support in the multi-asset inventory. Nearest distances use metres. Hangzhou counts measured records.','Sample|Total|Sheds|Measured|Nearest|Below 300 m|Hangzhou',[[r.scope,r.n,r.sheds,r.observed,round(r.nearest,2),r.under300,r.Hangzhou] for r in read('distance').itertuples()])
tab('S16','Conditional sensitivity in million CNY. Rent is annual. Group rows use the same 36 parks under alternative classifications. Differences are high minus low, in the opposite order to Table S12.','Scenario|LST (°C)|Stock|95% interval|Rent|95% interval',[[r.scenario,f(r.temperature,3) if pd.notna(r.temperature) else '—',f(r.value),ci(r.low,r.high),f(u.value,3),ci(u.low,u.high,3)] for r,u in zip(sc.iloc[:8].itertuples(),sc.iloc[8:].itertuples())])
assert len(captions)==22
(out/'captions.json').write_text(json.dumps(captions,indent=2),encoding='utf8')