"""Exploratory resource-normalized moisture regulation, from archived main campaign."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import t


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    keys = ['scenario', 'variant', 'seed']
    scenarios = ['water_stress', 'combined_faults']
    variants = ['BASELINE_FIFO_SENSOR', 'FULL_CPS']
    r = pd.read_csv(a.data/'full_v0183_pilot_run_metrics_raw.csv')
    s = pd.read_csv(a.data/'full_v0183_pilot_timeseries_long.csv')
    r = r[r.scenario.isin(scenarios) & r.variant.isin(variants)].copy()
    s = s[s.scenario.isin(scenarios) & s.variant.isin(variants)].copy()
    expected = {(sc,v,i) for sc in scenarios for v in variants for i in range(710000,710020)}
    assert len(r)==80 and not r.duplicated(keys).any()
    assert set(r[keys].itertuples(index=False,name=None))==expected
    assert not s.duplicated(keys+['zone','timestamp_s']).any()
    assert set(s.zone)=={'Z1','Z2'} and s.step_duration_s.eq(300).all()
    assert set(s[keys].itertuples(index=False,name=None))==expected
    assert (s.groupby(keys+['zone']).size()==s.groupby(keys+['zone']).size().index.get_level_values('scenario').map({'water_stress':24,'combined_faults':12})).all()
    cols = ['soil_vwc_after','step_duration_s','water_applied_l','water_infiltrated_l','drainage_l','application_loss_l']
    assert np.isfinite(s[cols].to_numpy(float)).all()
    h = s.step_duration_s/3600
    s['target_zone_h'] = s.soil_vwc_after.between(.245,.305)*h
    s['deficit_vwc_h'] = (.245-s.soil_vwc_after).clip(lower=0)*h
    s['retained_l'] = (s.water_infiltrated_l-s.drainage_l).clip(lower=0)
    g = s.groupby(keys,as_index=False).agg(target_zone_h=('target_zone_h','sum'),deficit_vwc_h=('deficit_vwc_h','sum'),water_l=('water_applied_l','sum'),retained_l=('retained_l','sum'),application_loss_l=('application_loss_l','sum'),drainage_l=('drainage_l','sum'))
    rc = keys+['energy.total_energy_j','agronomic.irrigation_water_l','agronomic.effective_water_l','agronomic.moisture_deficit_integral_vwc_h']
    d = g.merge(r[rc],on=keys,validate='one_to_one')
    for x,y in [('water_l','agronomic.irrigation_water_l'),('retained_l','agronomic.effective_water_l'),('deficit_vwc_h','agronomic.moisture_deficit_integral_vwc_h')]:
        np.testing.assert_allclose(d[x],d[y],rtol=1e-9,atol=1e-9)
    d['energy_j'] = d['energy.total_energy_j']
    d['target_zone_h_per_m3'] = d.target_zone_h/(d.water_l/1000).where(d.water_l>0)
    d['target_zone_h_per_MJ'] = d.target_zone_h/(d.energy_j/1e6).where(d.energy_j>0)
    d['retention_ratio'] = d.retained_l/d.water_l.where(d.water_l>0)
    metrics = ['target_zone_h','deficit_vwc_h','water_l','retained_l','application_loss_l','drainage_l','energy_j','target_zone_h_per_m3','target_zone_h_per_MJ','retention_ratio']
    rows=[]; counts=[]
    for sc in scenarios:
        sub=d[d.scenario.eq(sc)]
        b=sub[sub.variant.eq(variants[0])].set_index('seed').sort_index()
        c=sub[sub.variant.eq(variants[1])].set_index('seed').sort_index()
        assert b.index.equals(c.index) and len(b)==20
        for m in metrics:
            z=pd.concat([b[m].rename('baseline'),c[m].rename('cps')],axis=1).dropna()
            n=len(z)
            assert n>=2
            delta=z.cps-z.baseline
            half=t.ppf(.975,n-1)*delta.std(ddof=1)/np.sqrt(n)
            rows.append(dict(scenario=sc,metric=m,n_pairs=n,baseline_mean=z.baseline.mean(),cps_mean=z.cps.mean(),paired_difference=delta.mean(),ci95_low=delta.mean()-half,ci95_high=delta.mean()+half))
        better=c.deficit_vwc_h<b.deficit_vwc_h
        counts.append(dict(scenario=sc,n_pairs=20,deficit_reduced=int(better.sum()),deficit_reduced_without_more_water=int((better & (c.water_l<=b.water_l)).sum())))
    out=pd.DataFrame(rows)
    # Verify manuscript-reported values to their stated rounding precision.
    w=out[out.scenario.eq('water_stress')].set_index('metric')
    for m,expected_values in [('target_zone_h_per_m3',[.266,.851,.585,.490,.681]),('target_zone_h_per_MJ',[.715,2.291,1.576,1.318,1.833])]:
        np.testing.assert_allclose(w.loc[m,['baseline_mean','cps_mean','paired_difference','ci95_low','ci95_high']].to_numpy(float),expected_values,rtol=0,atol=.000501)
    assert counts[0]['deficit_reduced']==20 and counts[0]['deficit_reduced_without_more_water']==7
    a.output.mkdir(parents=True,exist_ok=True)
    d[keys+metrics].to_csv(a.output/'resource_normalized_run_metrics.csv',index=False)
    out.to_csv(a.output/'resource_normalized_paired_summary.csv',index=False)
    pd.DataFrame(counts).to_csv(a.output/'resource_normalized_pair_counts.csv',index=False)
    print(out.to_string(index=False))
    print(pd.DataFrame(counts).to_string(index=False))
    print('Q8: reported resource-normalized results matched')

if __name__=='__main__':
    main()
