# Offline reproduction instructions

Run from this package's root using Python 3.12 if available. Install dependencies in a dedicated virtual environment: `python -m pip install -r docs/requirements-analysis.txt`. NumPy, pandas and SciPy versions reproduce the tested Q7 statistical environment. This combined dependency list is proposed; a clean installation of the restricted package has not been verified. Do not run Python with `-O`.

Use fresh output directories outside the package, e.g. `../reproduced_q8`. Never overwrite archived inputs.

## Resource-normalized analysis (Q8)

    python analysis/resource_normalized/analyze_resource_normalized.py --data data/main_campaign --output ../reproduced_q8

Compare the three generated CSVs to analysis/resource_normalized/. This is an exploratory analysis of soil-moisture regulation, not crop water productivity.

## Factorial confirmation

Copy data/factorial_confirmation/runs.csv to a fresh directory ../reproduced_factorial/. Then run:

    python data/factorial_confirmation/analysis.py ../reproduced_factorial 940000 60

Compare paired_vs_reference.csv, interactions.csv and primary_contrasts.csv against the archived files. Figures are regenerated. The pilot's separate analyze.py and tables are also supplied; inspect its input/output conventions before use.

## Original P5 (Figure 13)

    python data/preventive_control/plot_fig13_preventive_q1.py --input data/preventive_control/timeseries_long.csv --zones data/preventive_control/zones.yaml --output ../reproduced_p5

Compare the audit outcomes and figures. zones.yaml is a documentary extract containing only the two stress thresholds required by this analysis. The traces and reported outcomes are unchanged.

## Figure 7

    python ns3_figure7/06_code/plot_figure7.py --results ns3_figure7/04_results --output ../figure7_from_archive
    python ns3_figure7/06_code/run_final_campaign.py --package ns3_figure7 --output ../recomputed_figure7
    python ns3_figure7/06_code/verify_reproduction.py --reference ns3_figure7/04_results --reproduced ../recomputed_figure7

The final two commands recalculate and check 31 archived result files; no new ns-3 simulation is performed. The supplied C++ and environment/protocol records describe the network experiment (ns-3 3.46.1, LoRaWAN v0.3.5). Independent reruns were not verified. Review third-party license obligations before distributing the C++ source. The offline availability calculation is not the integrated CPS.

## Other Python simulation campaigns

Archived run-level and trajectory tables and available statistical summaries are supplied. The complete CPS engines and executable campaign YAMLs are intentionally withheld; see experimental_protocol.yaml for the documentary campaign scope. The archive is not a standalone simulator. Numerical reproduction of the historical Moringa replay is not supported because the original observations are restricted.

## Integrity

SHA256SUMS.txt records the final local candidate's files, excluding itself. Verify SHA-256 hashes after copying. Hashes demonstrate file integrity, not scientific validity or authorization.
