"""Run with python -B scripts/reproduce_all.py from the extracted archive."""
import sys,os
sys.dont_write_bytecode=True
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
from common import *
from threadpoolctl import threadpool_limits
with threadpool_limits(limits=1):
    import thermal,estates,sensitivity,rings,display_tables
def tab(name):return pd.read_csv(T/(name+'.csv'))
def test(v,w,t=5e-6):np.testing.assert_allclose(v,w,rtol=0,atol=t)
test(tab('thermal').n,[489]*4+[439]*4+[461]*4)
test(tab('thermal').pct,[4.20148,.84753,6.37030,11.92083,1.87950,5.81823,-2.33628,7.40017,-.03357,6.22064,-3.70225,-5.11455],.00002)
test(tab('contrasts').p.iloc[[3,10]],[.060238,.006302])
test(tab('threshold').sort_values('rss').cut.iloc[0],38.33)
test(tab('original').iloc[1][['G','se','p']].astype(float),[88,.034735,.000249])
test(tab('blocks').n_clusters,[88]*6+[80]*6+[346]*6)
test(tab('blocks').pct_per_within_sample_1sd.iloc[3:6],[8.2451,10.1006,-8.2298],.0001)
test(tab('land').pct.iloc[[-4,26]],[16.53443,10.76749],.00002)
test(tab('selection').n_parks[:4],[100,48,48,14])
assert tab('selection').ci95_spans_zero.all()
test(tab('calendar').estimate.iloc[[0,1,4]],[-.060013,-.139428,-.115499])
test(tab('distance').observed,[2176,1772,800,392])
test(tab('decomposition').share.iloc[:2],[41.059662,15.794845])
test(tab('windows').pct_effect.iloc[[27,31]],[1.309986,1.570659])
test(tab('scenarios').value.iloc[[6,7]],[12.0726,-28.1449],.0001)
assert len(tab('draws'))==2000
sparse=tab('proximity').query('n_obs==5 and n_clusters==2')
assert len(sparse)>0 and sparse.estimate.isna().all()
test(tab('rings').n_pre_and_post.iloc[[16,46]],[88,88])
try:cluster(pd.DataFrame(),'missing')
except KeyError:pass
else:raise AssertionError('Missing field accepted')
p=market()
assert p.loc[p.asset_class.eq('Residential_Rent')&p.city_en.eq('Hangzhou'),'verified'].sum()==389
from collections import Counter
units=load('Units')
leases=p[(p.asset_class=='Residential_Rent')&p.city_en.eq('Hangzhou')]
def pairs(area,rent):return Counter(zip(area.round(6),rent.round(6)))
u=pairs(units.unit_area_m2,np.exp(units.log_unit_rent)/units.unit_area_m2)
m=pairs(np.exp(leases.ln_area),np.exp(leases.log_price))
assert len(leases)==391 and sum((u&m).values())==389
reg=load('parks_100_national_registry')
test([(reg[k]<2022).sum() for k in ['open_year','open_calendar_year']],[55,72])
report=dict(passed=True,seed=330140,rows={f.stem:len(pd.read_csv(f)) for f in sorted(T.glob('*.csv'))})
(ROOT/'outputs/reproduction_summary.json').write_text(json.dumps(report,indent=2))
print(report)
