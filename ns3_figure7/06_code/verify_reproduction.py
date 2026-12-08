"""Compare all 31 archived final CSV/CSV.GZ files against regenerated results."""
import argparse
from pathlib import Path
import pandas as pd

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--reference', type=Path, required=True)
p.add_argument('--reproduced', type=Path, required=True)
a = p.parse_args()
reference, reproduced = a.reference.resolve(), a.reproduced.resolve()
if reference == reproduced:
    raise ValueError('Reference and reproduced paths must differ')
files = sorted(f for f in reference.iterdir() if f.is_file() and f.name.endswith(('.csv', '.csv.gz')))
if len(files) != 31:
    raise ValueError(f'Expected 31 archived final CSV files; found {len(files)}')
raw = [f for f in files if f.name.endswith('.csv.gz')]
if {f.name for f in raw} != {f'7Days_CPS_Seed_{s:02d}.csv.gz' for s in range(1, 11)}:
    raise ValueError('Unexpected seed-file inventory')
failures = []
for f in files:
    try:
        old = pd.read_csv(f, low_memory=False)
        new = pd.read_csv(reproduced / f.name, low_memory=False)
        if f in raw:
            for d in (old, new):
                assert len(d) == 112840
                keys = ['seed', 'condition', 'experiment', 'calendar', 'zone', 'timestamp_s']
                assert not d.duplicated(keys).any()
                assert d.groupby(keys[:4]).size().eq(14105).all()
        pd.testing.assert_frame_equal(old, new, check_dtype=False, check_exact=False,
                                      rtol=1e-9, atol=1e-9)
        print(f'OK {f.name}: {len(old)} rows', flush=True)
    except (AssertionError, OSError, ValueError) as exc:
        failures.append(f.name)
        print(f'FAIL {f.name}: {str(exc)[:600]}', flush=True)
print(f'Compared: {len(files)}; passed: {len(files)-len(failures)}; failed: {len(failures)}')
if failures:
    raise SystemExit(1)
print('ARCHIVED FINAL RESULTS: NUMERICALLY MATCHED')
