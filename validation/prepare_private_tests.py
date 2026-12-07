"""Validate the private frozen ZIP and extract the original test fixtures."""
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from wp2a_core import fingerprint, extract_inputs
from wp2c_engine import WP1_SHA

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    args = p.parse_args()
    actual = fingerprint(args.archive)
    if actual != WP1_SHA:
        raise SystemExit(f'Frozen archive hash mismatch: {actual}')
    target = ROOT / 'src/scratch_inputs'
    # A previously extracted same-sized file could be stale; require a clean target.
    if target.exists():
        raise SystemExit(f'Remove or move existing private test fixtures before extraction: {target}')
    print(extract_inputs(args.archive, target))
