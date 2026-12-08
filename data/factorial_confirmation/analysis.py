"""Run beside runs.csv. Percentile paired bootstrap intervals are pointwise."""
from itertools import product,combinations
from pathlib import Path
import numpy as np
import pandas as pd
import sys
out=Path(sys.argv[1]); start=int(sys.argv[2]); count=int(sys.argv[3])
df=pd.read_csv(out/'runs.csv')
keys=['p','w','sigma']; nominal=(.65,.70,.010)
metrics=list(df.columns[6:])
assert len(df)==112*count and not df.duplicated(['scenario','seed','variant']+keys).any()
assert df[metrics].notna().all().all()
idx=np.random.default_rng(20261203).integers(0,count,(5000,count))
def summary(v):
    assert v.shape==(count,len(metrics))
    interval=np.quantile(v[idx].mean(axis=1),[.025,.975],axis=0)
    return [dict(metric=m,mean=v[:,j].mean(),lo95=interval[0,j],hi95=interval[1,j]) for j,m in enumerate(metrics)]
comparisons=[]; contrasts=[]
for scenario,part in df.groupby('scenario'):
    base=part[part.variant=='BASELINE_FIFO_SENSOR'].set_index('seed').sort_index()
    full=part[part.variant=='FULL_CPS']
    cells={}
    for k,a in full.groupby(keys):
        a=a.set_index('seed').sort_index()
        assert list(a.index)==list(base.index)==list(range(start,start+count))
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

# Primary contrasts fixed before running the independent seed set.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 2, figsize=(8.5,6.1),gridspec_kw={'height_ratios':[1.45,1]})
plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none'})
protocols=[
    ('water_stress','agronomic.irrigation_water_l','sigma',.0095,'w',.70,'Irrigation water (L)','L'),
    ('valve_failure','safety.hazard_exposure_s','w',.6475,'sigma',.010,'Hazard exposure (s)','s')
]
rows=[]
for j,(sc,metric,factor,low,fixed,fval,label,unit) in enumerate(protocols):
    sub=df[(df.scenario==sc)&(df.variant=='FULL_CPS')&(df[fixed]==fval)]
    wide=sub.pivot(index='seed',columns=['p',factor],values=metric)
    ref=.01 if factor=='sigma' else .7
    differences=wide[.585,low]-wide[.65,low]-wide[.585,ref]+wide[.65,ref]
    sample=differences.to_numpy()
    boot=sample[idx].mean(axis=1)
    ci=np.quantile(boot,[.0125,.025,.975,.9875])
    rows.append(dict(scenario=sc,interaction='p:'+factor,unit=unit,mean=sample.mean(),lo95=ci[1],hi95=ci[2],lo97_5=ci[0],hi97_5=ci[3],seeds=count))
    ax=axes[0,j]
    for level,style,color in zip(sorted(sub[factor].unique()),['o-','s--','^:'],['#006D77','#B45014','#57538A']):
        series=sub[sub[factor]==level].groupby('p')[metric].mean()
        ax.plot(series.index,series.values,style,color=color,label=f'{level:g}',markerfacecolor='white')
    ax.legend(title=(r'$\sigma_{\theta,\mathrm{safe}}$ (m³/m³)' if j==0 else r'$w_{13}$'),fontsize=8,frameon=False)
    ax.set_xticks([.585,.65,.715]);ax.set_xlabel('Allowable depletion fraction, p');ax.set_ylabel(label)
    ax.set_title(['A   Water stress','B   Valve failure'][j],loc='left',fontsize=11)
    ax=axes[1,j]
    ax.axhline(0,color='#999999',lw=.8);ax.scatter(range(1,count+1),sample,s=13,color='#637C89',alpha=.65)
    ax.axhline(sample.mean(),color='#006D77',lw=1.5)
    ax.set_xlabel('Paired seed index');ax.set_ylabel(f'Interaction ({unit})');ax.set_title(['C   Water interaction by seed','D   Safety interaction by seed'][j],loc='left',fontsize=11)
for ax in axes.flat:
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.16)
fig.tight_layout()
for ext in ('pdf','svg','png'): fig.savefig(out/f'Joint_sensitivity.{ext}',dpi=600)
plt.close(fig)
pd.DataFrame(rows).to_csv(out/'primary_contrasts.csv',index=False)
(out/'caption.txt').write_text(f"Joint sensitivity of FULL_CPS across {count} paired seeds, {start}–{start+count-1}. A and B show mean outcomes across the factorial slices at w13 = 0.70 and sigma = 0.010 m³/m³, respectively. C and D show paired seed-level differences of differences for p = 0.585 vs 0.650 and, respectively, sigma = 0.0095 vs 0.0100 or w13 = 0.6475 vs 0.7000. Horizontal teal lines are mean contrasts. See primary_contrasts.csv for paired bootstrap intervals (5,000 resamples).",encoding='utf8')
