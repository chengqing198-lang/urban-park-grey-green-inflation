from parks import *
def fit_residual(design, targets):
    return targets - design @ np.linalg.lstsq(design, targets, rcond=None)[0]


def fixed_effects(frame, names):
    return pd.get_dummies(frame[list(names)].astype(str), drop_first=True, dtype=float).to_numpy()


def park_inference(estimate, scores, parks):
    city = pd.Series(scores, index=parks.index).groupby(parks.city_id).sum().to_numpy()
    n, g = len(scores), len(city)
    park_se = np.sqrt(n / (n - 1) * (scores @ scores))
    city_se = np.sqrt(g / (g - 1) * (city @ city))
    lat, lon = np.deg2rad(parks[["centroid_lat", "centroid_lon"]].to_numpy()).T
    half_chord = (np.sin(np.subtract.outer(lat, lat) / 2)**2 +
                  np.outer(np.cos(lat), np.cos(lat)) * np.sin(np.subtract.outer(lon, lon) / 2)**2)
    distance = 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(half_chord, 0, 1)))
    kernel = np.clip(1 - distance / 100, 0, 1)
    conley_se = np.sqrt(max(0, n / (n - 1) * (scores @ kernel @ scores)))
    return dict(n=n, cities=g, estimate=estimate, park_se=park_se,
                park_p=2 * stats.t.sf(abs(estimate / park_se), n - 1), city_se=city_se,
                city_p=2 * stats.t.sf(abs(estimate / city_se), g - 1), conley_se=conley_se,
                conley_p=2 * stats.norm.sf(abs(estimate / conley_se)))


def park_mean(values, parks):
    values = values.dropna()
    estimate = values.mean()
    return park_inference(estimate, (values.to_numpy() - estimate) / len(values), parks.loc[values.index])


def period_means(matrix, parks):
    pre = matrix.columns.to_numpy()[None, :] < parks.open_year.to_numpy()[:, None]
    # Compare the actual year to the first treated summer for every pair.
    return matrix.where(~pre).mean(axis=1), matrix.where(pre).mean(axis=1)


def park_fe(matrix, parks):
    long = matrix.stack().dropna().rename("outcome").reset_index()
    long["post"] = long.year.ge(long.park_id.map(parks.open_year)).astype(float)
    base = np.column_stack([np.ones(len(long)), fixed_effects(long, ["park_id", "year"])])
    y, x = fit_residual(base, long[["outcome", "post"]].to_numpy()).T
    strength = x @ x
    beta = (x @ y) / strength
    scores = pd.Series(x * (y - beta * x) / strength).groupby(long.park_id).sum()
    return park_inference(beta, scores.reindex(parks.index, fill_value=0).to_numpy(), parks)


def calendar_centered(matrix, parks):
    centered = matrix - matrix.mean()
    post, pre = period_means(centered, parks)
    park = post - pre
    valid = park.notna()
    estimate = park.loc[valid].mean()
    pre_mask = matrix.columns.to_numpy()[None, :] < parks.open_year.to_numpy()[:, None]
    pre_support = matrix.notna().to_numpy() & pre_mask
    post_support = matrix.notna().to_numpy() & ~pre_mask
    weights = post_support / np.maximum(1, post_support.sum(1))[:, None]
    weights -= pre_support / np.maximum(1, pre_support.sum(1))[:, None]
    year_scores = centered.fillna(0).to_numpy() @ (weights[valid].mean(0) / matrix.count().clip(lower=1))
    scores = (park - estimate).fillna(0) / valid.sum() - year_scores
    return dict(**park_inference(estimate, scores.to_numpy(), parks), n_pre_and_post=int(valid.sum()))



allrows=[]
for ring in [r0,r1]:
 for out in [lst,'l89_ndvi','s2_ndvi',v,'ae_l2_shift_from_2017']:
    z=mat(ring,out)-mat(c,out)
    effect=delta(z)
    early=p.open_year.lt(2022)
    post0,pre0=period_means(z.drop(columns=2022),p)
    for label,result in zip(['All','Early','Late','Omit 2022','Centered','Two-way FE'],[park_mean(effect,p),park_mean(effect[early],p),park_mean(effect[~early],p),park_mean(post0-pre0,p),calendar_centered(z,p),park_fe(z,p)]):
        allrows.append(dict(ring=ring,outcome=out,spec=label,**result))
save(allrows,'rings')
