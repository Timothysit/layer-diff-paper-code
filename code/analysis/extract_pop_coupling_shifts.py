"""
Build the intermediates behind Figure S2 from the population coupling shuffles.

Figure S2 applies the linear-shift test to population coupling: each cell's
coupling to the population rate is recomputed with the cell's activity shifted
in time, and the value at zero shift is compared against the distribution over
all shifts.  The analysis writes one file per session holding a cells x shifts
matrix for each behavioural state, 270 MB in all, of which the panels draw two
sessions cell by cell and reduce the rest to a mean over cells.

This script writes those two things and nothing else:

``pop_coupling_shift_summary.csv`` -- one row per session per shift per state
    The mean coupling over the cells of that session, which is all panel B
    reads.
``<genotype>_<exp>_pop_coupling_shift.npz`` -- the two example sessions
    The full cells x shifts matrix of each state, for the heatmaps of panel A,
    with the cells already in the order the panel sorts them into.

Like the other scripts here it reads data that is not part of the published
dataset; its output is.

Inputs, from the shuffled population coupling folder
----------------------------------------------------
<exp>_pop_coupling_shuffles.npz
    ``cell_shuffle_pop_coupling_stationary`` and ``..._movement``, each cells x
    shifts, the shift axis in ``shift_bins``, and the session identifiers.

Usage
-----
    python code/analysis/extract_pop_coupling_shifts.py --dry-run
    python code/analysis/extract_pop_coupling_shifts.py
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plotting import config  # noqa: E402


DEFAULT_SOURCE = os.environ.get(
    'LAYER_DIFF_SVCA_SHUFFLES',
    '/home/timsit/Dropbox/layerDiffPaperData/twop-SVCA-data/shuffled')

OUTPUT_FOLDER = 'pop-coupling-shift'
SUMMARY_TABLE = 'pop_coupling_shift_summary.csv'

# The two sessions drawn cell by cell in panel A
EXAMPLES = {
    'camkii': 'TS021_2022-08-24_1',
    'rbp4': 'TS020_2022-07-04_3',
}

# Behavioural state as it is named in the npz, and in the published dataset
STATES = ['stationary', 'movement']

# Width of one time bin, which turns the shift axis into seconds
TIME_BIN = 1.2


def session_paths(source):
    paths = sorted(glob.glob(os.path.join(source, '*_pop_coupling_shuffles.npz')))
    if not paths:
        raise FileNotFoundError('No shuffle files found in %s' % source)
    return paths


def summarise(paths):
    """The mean coupling over cells, per session per shift per state."""
    rows = []
    for path in paths:
        with np.load(path, allow_pickle=True) as data:
            shifts = data['shift_bins']
            for state in STATES:
                coupling = data['cell_shuffle_pop_coupling_%s' % state]
                rows.append(pd.DataFrame(dict(
                    subject=str(data['mouse_name']),
                    exp_date=str(data['exp_date']),
                    exp_num=str(data['exp_num']),
                    genotype=str(data['genotype']),
                    state=state,
                    shift=shifts,
                    shift_seconds=shifts * TIME_BIN,
                    mean_pop_coupling=coupling.mean(axis=0),
                    n_cells=coupling.shape[0],
                )))
    return pd.concat(rows, ignore_index=True)


def extract_example(path, genotype):
    """
    One example session's full matrices, cells already sorted.

    Each state is sorted by its own zero-shift coupling, strongest at the top,
    which is the ordering the panel draws.
    """
    with np.load(path, allow_pickle=True) as data:
        shifts = data['shift_bins']
        zero = int(np.where(shifts == 0)[0][0])

        session = dict(
            genotype=genotype,
            exp_id='%s_%s_%s' % (data['mouse_name'], data['exp_date'],
                                 data['exp_num']),
            shift_bins=shifts,
            shift_seconds=shifts * TIME_BIN,
        )
        for state in STATES:
            coupling = data['cell_shuffle_pop_coupling_%s' % state]
            order = np.argsort(coupling[:, zero])[::-1]
            session['pop_coupling_%s' % state] = coupling[order, :]

    return session


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', default=DEFAULT_SOURCE,
                        help='shuffled coupling folder (default: %(default)s)')
    parser.add_argument('--dest', default=config.data_path(OUTPUT_FOLDER),
                        help='where to write the output (default: %(default)s)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    paths = session_paths(args.source)
    print('Reading %d sessions from %s' % (len(paths), args.source))

    if args.dry_run:
        print('  would write %s' % os.path.join(args.dest, SUMMARY_TABLE))
        for genotype, exp_id in EXAMPLES.items():
            print('  would write %s'
                  % os.path.join(args.dest,
                                 '%s_%s_pop_coupling_shift.npz'
                                 % (genotype, exp_id)))
        return

    os.makedirs(args.dest, exist_ok=True)

    summary = summarise(paths)
    path = os.path.join(args.dest, SUMMARY_TABLE)
    summary.to_csv(path, index=False)
    print('  wrote %s (%d rows, %.1f MB)'
          % (path, len(summary), os.path.getsize(path) / 1e6))

    for genotype, exp_id in EXAMPLES.items():
        source_path = os.path.join(
            args.source, '%s_pop_coupling_shuffles.npz' % exp_id)
        if not os.path.exists(source_path):
            raise FileNotFoundError(
                'Example session %s not found in %s' % (exp_id, args.source))
        session = extract_example(source_path, genotype)
        path = os.path.join(
            args.dest, '%s_%s_pop_coupling_shift.npz' % (genotype, exp_id))
        np.savez_compressed(path, **session)
        print('  wrote %s (%d cells, %.1f MB)'
              % (path, session['pop_coupling_stationary'].shape[0],
                 os.path.getsize(path) / 1e6))


if __name__ == '__main__':
    main()
