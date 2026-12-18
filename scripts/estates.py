from housing import models,v,n,d
from common import *
out=[]; orig=[]
cl='spatial_block_2km'
for name,(y,ct,fe) in json.loads((data/'design.json').read_text()).items():
    x=load(name).dropna(subset=[y,'cooling_c',v,n,d]).copy()
    cluster(x,cl)
    x['anon_obs_id']=x.index.astype(str)
    for terms in [['cooling_c','vhr1m_cov_z'],['cooling_c',d,'vhr1m_cov_z']]:
        for r in ols(x,terms,ct,fe,cl,y):orig.append(dict(cohort=name,K=len(terms),**r))
    out+=models(x,name,'Common',ct+['cooling_c'],fe,cl,y,[v,n,d],[v,n,d],len(x))
save(out,5)
save(orig,'original')
print(pd.DataFrame(orig).iloc[:5].to_string(index=False))
print(pd.DataFrame(out)[['asset','exposure','pct_per_within_sample_1sd','p_cluster']].round(5).to_string(index=False))
