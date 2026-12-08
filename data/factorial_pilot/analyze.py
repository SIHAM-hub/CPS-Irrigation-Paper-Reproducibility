"""Run beside runs.csv. Percentile paired bootstrap intervals are pointwise."""
from itertools import product,combinations
from pathlib import Path
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
df=pd.read_csv(out/'runs.csv')
keys=['p','w','sigma']; nominal=(.65,.70,.010)
metrics=list(df.columns[6:])
assert len(df)==2240 and not df.duplicated(['scenario','seed','variant']+keys).any()
assert df[metrics].notna().all().all()
idx=np.random.default_rng(20261203).integers(0,20,(5000,20))
def summary(v):
    assert v.shape==(20,len(metrics))
    interval=np.quantile(v[idx].mean(axis=1),[.025,.975],axis=0)
    return [dict(metric=m,mean=v[:,j].mean(),lo95=interval[0,j],hi95=interval[1,j]) for j,m in enumerate(metrics)]
comparisons=[]; contrasts=[]
for scenario,part in df.groupby('scenario'):
    base=part[part.variant=='BASELINE_FIFO_SENSOR'].set_index('seed').sort_index()
    full=part[part.variant=='FULL_CPS']
    cells={}
    for k,a in full.groupby(keys):
        a=a.set_index('seed').sort_index()
        assert list(a.index)==list(base.index)==list(range(710000,710020))
        cells[k]=a[metrics].to_numpy()
        for s in summary(cells[k]-base[metrics].to_numpy()):
            comparisons.append(dict(scenario=scenario,**dict(zip(keys,k)),**s))
    assert len(cells)==27
    for k in cells:
        for order in (2,3):
            for axes in combinations(range(3),order):
                if any(k[j]==nominal[j] for j in axes):continue
                contrast=np.zeros_like(cells[k])
                for bits in product((0,1),repeat=order):
                    corner=list(k)
                    for bit,j in zip(bits,axes):
                        if not bit: corner[j]=nominal[j]
                    contrast+=(-1)**(order-sum(bits))*cells[tuple(corner)]
                for s in summary(contrast):
                    contrasts.append(dict(scenario=scenario,**dict(zip(keys,k)),interaction=':'.join(keys[j] for j in axes),**s))
pd.DataFrame(comparisons).to_csv(out/'paired_vs_reference.csv',index=False)
pd.DataFrame(contrasts).to_csv(out/'interactions.csv',index=False)
