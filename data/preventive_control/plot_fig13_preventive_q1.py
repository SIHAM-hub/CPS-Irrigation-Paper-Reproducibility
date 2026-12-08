#!/usr/bin/env python3
"""Figure 13: original P5 versus no prevention. Use the supplied two-arm trace extract and zones.yaml. Outputs: PDF, SVG, PNG and audit JSON."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t
import yaml

FULL = 'P5_ORIGINAL'
CONTROL = 'ABLATION_NO_PREVENTION'
SEEDS = set(range(880000, 880060))
ZONES = ('Z1', 'Z2')
TEAL = '#146F79'
RUST = '#C66531'
GRID = '#E6EBEF'
INK = '#25323E'
OUTAGE = '#F4F6F7'


def load(input_file: Path, zone_file: Path):
    if not input_file.is_file():
        raise FileNotFoundError(f'CSV absent: {input_file}')
    if not zone_file.is_file():
        raise FileNotFoundError(f'Zone configuration absente: {zone_file}')
    data = pd.read_csv(input_file, low_memory=False)
    required = {'scenario', 'variant', 'seed', 'timestamp_s', 'step_duration_s',
                'zone', 'soil_vwc_after', 'water_applied_l'}
    if required - set(data):
        raise ValueError(f'Colonnes manquantes: {sorted(required - set(data))}')
    data = data[data.scenario.eq('q19_prospective') &
                data.variant.isin((FULL, CONTROL)) &
                data.zone.isin(ZONES)].copy()
    data['timestamp_s'] = pd.to_numeric(data['timestamp_s'], errors='raise')
    data['step_duration_s'] = pd.to_numeric(data['step_duration_s'], errors='raise')
    for v in ('soil_vwc_after', 'water_applied_l'):
        data[v] = pd.to_numeric(data[v], errors='raise')
    if data.empty:
        raise ValueError('Aucune trace q19_prospective avec P5_ORIGINAL / ABLATION_NO_PREVENTION.')
    keys = ['seed', 'timestamp_s', 'zone']
    supports = []
    for variant in (CONTROL, FULL):
        part = data[data.variant.eq(variant)]
        if set(part.seed.unique()) != SEEDS:
            raise ValueError(f'Seeds inattendues dans {variant}: {sorted(set(part.seed.unique()) ^ SEEDS)}')
        if part.duplicated(keys).any():
            raise ValueError(f'Doublons de clés dans {variant}')
        supports.append(set(map(tuple, part[keys].itertuples(index=False, name=None))))
    if supports[0] != supports[1]:
        raise ValueError('Supports temporels non appariés entre P5 et témoin')
    if len(supports[0]) != 60 * 2 * 144:
        raise ValueError(f'17280 états par configuration attendus, {len(supports[0])} observés')
    if not np.all(data['step_duration_s'].to_numpy() == 300):
        raise ValueError('Une durée de pas temporel différente de 300 s a été détectée')
    if (data[['soil_vwc_after','water_applied_l']].isna().any().any() or
        (data.water_applied_l < 0).any()):
        raise ValueError('Mesures manquantes ou eau appliquée négative')
    cfg = yaml.safe_load(zone_file.read_text(encoding='utf-8'))
    thresholds = {zone: float(cfg['zones'][zone]['theta_stress']) for zone in ZONES}
    data.sort_values(['variant', 'seed', 'zone', 'timestamp_s'], inplace=True)
    data['hour'] = (data['timestamp_s'] + data['step_duration_s']) / 3600.0
    # Source series preserve both zones and all independent seed trajectories.
    return data, thresholds, len(supports[0])


def mean_ci(d: pd.DataFrame, metric: str):
    rows = []
    for hour, group in d.groupby('hour', sort=True):
        vals = group[metric].to_numpy(float)
        if len(vals) != 60:
            raise ValueError(f'Un temps contient {len(vals)} seeds et non 60: h={hour}')
        mean = vals.mean()
        half = t.ppf(.975, 59) * vals.std(ddof=1) / np.sqrt(60)
        rows.append([hour, mean, mean - half, mean + half])
    return np.array(rows, dtype=float)


def audit(data: pd.DataFrame, thresholds: dict, source_file: Path):
    checks = {}
    for v in (CONTROL, FULL):
        sub = data[data.variant.eq(v)]
        threshold = sub.zone.map(thresholds)
        sub = sub.assign(stressed=sub.soil_vwc_after < threshold)
        groups = sub.groupby(['seed','zone'], sort=False)
        n_cross = int(groups.stressed.any().sum())
        by_seed = sub.assign(stress_h=sub.stressed * sub.step_duration_s / 3600.0).groupby('seed').stress_h.sum()
        water = sub.groupby('seed').water_applied_l.sum()
        energy = None
        if 'pump_energy_j' in sub.columns:
            energy = float(sub.groupby('seed').pump_energy_j.sum().mean()/1000.0)
        checks[v] = {
            'crossing_trajectories_out_of_120': n_cross,
            'mean_total_stress_zone_h_per_seed': float(by_seed.mean()),
            'mean_water_l_per_seed': float(water.mean()),
            'mean_energy_kj_per_seed': energy,
        }
    if checks[CONTROL]['crossing_trajectories_out_of_120'] != 40 or checks[FULL]['crossing_trajectories_out_of_120'] != 22:
        raise ValueError(f'Contrôle des franchissements différent du rapport confirmatoire: {checks}')
    if abs(checks[CONTROL]['mean_total_stress_zone_h_per_seed'] - 1.0361111) > 1e-3:
        raise ValueError('Durée de stress témoin incompatible avec le rapport confirmé')
    if abs(checks[FULL]['mean_total_stress_zone_h_per_seed'] - 0.4861111) > 1e-3:
        raise ValueError('Durée de stress P5 incompatible avec le rapport confirmé')
    if abs(checks[CONTROL]['mean_water_l_per_seed'] - 1650) > .2 or abs(checks[FULL]['mean_water_l_per_seed'] - 1926.6667) > .2:
        raise ValueError('Eau appliquée incompatible avec le rapport confirmé')
    sha = hashlib.sha256(source_file.read_bytes()).hexdigest()
    return {'source_sha256': sha, 'scenario': 'q19_prospective', 'seeds': '880000–880059',
            'n_seeds': 60, 'samples_per_arm': 17280, 'zones': list(ZONES),
            'thresholds_vwc': thresholds, 'outcomes': checks,
            'statistics': 'Pointwise 95% Student-t CI across 60 independent seeds; per-zone curves',
            'note': 'Only the two article-reported arms are included in the distributed extract.'}


def draw(data: pd.DataFrame, thresholds: dict, output: Path):
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8.3,
        'axes.labelsize': 8.2, 'axes.titlesize': 9.0,
        'xtick.labelsize': 7.6, 'ytick.labelsize': 7.6,
        'legend.fontsize': 8.0, 'axes.linewidth': .75,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'figure.facecolor':'white', 'axes.facecolor':'white',
        'text.color':INK, 'axes.labelcolor': INK,
        'xtick.color':INK, 'ytick.color':INK,
    })
    # Zone-level moisture (A/B), then prespecified agronomic endpoint (C)
    # and its water cost (D) aggregated across the same two zones.
    d = data.copy()
    d['stress_h_step'] = (d['soil_vwc_after'] < d['zone'].map(thresholds)).astype(float) * d['step_duration_s']/3600
    paired = d.groupby(['variant','seed','hour'],as_index=False).agg(
        step_stress_zone_h=('stress_h_step','sum'),
        step_total_water_l=('water_applied_l','sum'))
    paired.sort_values(['variant','seed','hour'],inplace=True)
    paired['cumulative_stress_zone_h'] = paired.groupby(['variant','seed'],sort=False)['step_stress_zone_h'].cumsum()
    paired['cumulative_water_l'] = paired.groupby(['variant','seed'],sort=False)['step_total_water_l'].cumsum()
    if len(paired) != 60*144*2:
        raise ValueError('Agrégation sur les deux zones incomplète')

    fig, axes = plt.subplots(2, 2, figsize=(7.35, 5.65))
    fig.subplots_adjust(left=.095, right=.988, top=.855, bottom=.102, wspace=.31, hspace=.40)
    labels = {
        FULL: ('Proposed CPS', TEAL, '-'),
        CONTROL: ('CPS without preventive control', RUST, '--')
    }
    panels = [
        (axes[0,0], d[d.zone.eq('Z1')], 'soil_vwc_after', 'A  Zone 1: soil water content', 'Soil water content (m³/m³)', 'Z1'),
        (axes[0,1], d[d.zone.eq('Z2')], 'soil_vwc_after', 'B  Zone 2: soil water content', 'Soil water content (m³/m³)', 'Z2'),
        (axes[1,0], paired, 'cumulative_stress_zone_h', 'C  Cumulative local stress', 'Cumulative stress (zone·h)', None),
        (axes[1,1], paired, 'cumulative_water_l', 'D  Total cumulative irrigation', 'Cumulative irrigation (L)', None),
    ]
    for ax, df, metric, name, ylabel, zone in panels:
        ax.axvspan(1, 10, color=OUTAGE, zorder=0)
        for variant in (FULL, CONTROL):
            label, color, style = labels[variant]
            series = mean_ci(df[df.variant.eq(variant)], metric)
            ax.plot(series[:,0],series[:,1],style,color=color,lw=1.75,
                    label=label,zorder=3)
            ax.fill_between(series[:,0],series[:,2],series[:,3],color=color,
                            alpha=.12,edgecolor='none',zorder=1)
        if zone is not None:
            ax.axhline(thresholds[zone],ls=(0,(3,2)),color='#6D7680',lw=1.0,
                       label='Local stress threshold',zorder=2)
            ax.set_ylim(.2375,.2635)
            ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.3f'))
        else:
            ax.set_ylim(bottom=0)
        ax.set_xlim(0,12.05)
        ax.set_xticks(np.arange(0,13,2))
        ax.set_title(name,loc='left',fontweight='semibold',pad=8)
        ax.set_xlabel('Simulation time (h)')
        ax.set_ylabel(ylabel)
        ax.grid(axis='y',color=GRID,linewidth=.62)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(length=3,width=.65)
    hs,ls=axes[0,0].get_legend_handles_labels()
    fig.legend(hs,ls,loc='upper center',bbox_to_anchor=(.54,.985),
               ncol=3,frameon=False,columnspacing=2.3,handlelength=2.8)
    output.mkdir(parents=True,exist_ok=True)
    stem = output/'Fig13_Original_P5_Preventive_v0183'
    for ext in ('png','pdf','svg'):
        fig.savefig(stem.with_suffix('.'+ext),dpi=600,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
    return stem


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--zones',type=Path,default=Path('configs/zones.yaml'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    df, thresholds, count = load(args.input,args.zones)
    outcomes = audit(df, thresholds, args.input)
    stem = draw(df, thresholds, args.output)
    audit_path = args.output/'Fig13_Original_P5_audit.json'
    audit_path.write_text(json.dumps(outcomes,indent=2,ensure_ascii=False), encoding='utf-8')
    print('FIGURE 13 : OK')
    print('Scenario: q19_prospective; Original P5 vs no prevention')
    print('Seeds: 60 paired 880000–880059; samples/arm:',count)
    print('Duplicate keys / unmatched keys: 0 / 0')
    for v,k in outcomes['outcomes'].items():
        print(f"{v}: crossings {k['crossing_trajectories_out_of_120']}/120; "
              f"stress {k['mean_total_stress_zone_h_per_seed']:.4f} h/seed; "
              f"water {k['mean_water_l_per_seed']:.1f} L/seed")
    print('PNG 600 dpi / PDF / SVG:',stem)
    print('Audit:',audit_path)


if __name__=='__main__':
    main()
