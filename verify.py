"""Compare a local analysis with the archived tables. Run from the project root."""
from pathlib import Path
import argparse
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--simulation', action='store_true', help='check only raw-data-free outputs')
args = parser.parse_args()
simulation = {'formal_sim', 'formal_epsilon', 'roots', 'double', 'tangent', 'enclosure', 'finite', 'finite_oracle'}
count = 0
for ref in sorted(Path('reference').glob('*.csv')):
    if ref.name.startswith('.') or (args.simulation and ref.stem not in simulation):
        continue
    dest = Path('V5/numeric' if ref.stem == 'checks' else 'V3/results') / ref.name
    actual, expected = pd.read_csv(dest), pd.read_csv(ref)
    try:
        pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-7, atol=1e-10)
    except AssertionError:
        print('Mismatch in', dest)
        raise
    count += 1
if count != (len(simulation) if args.simulation else 18):
    raise RuntimeError('Unexpected reference file count')
print(f'{count} reference tables matched.')
