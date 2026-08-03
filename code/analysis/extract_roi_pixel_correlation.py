"""
Build the intermediates behind Figure S7H-I: do the 4-pixel ROIs track the cells?

Taking each soma's activity from the central four pixels of its Suite2p ROI
removes the size-to-noise relationship of panels C to E, but it is only worth
doing if the smaller readout still reports the same cell.  The check correlates
every 4-pixel trace against every full-ROI trace of the same imaging plane and
compares the matched pairs, on the diagonal of that matrix, against mismatched
ones, taken from the first off-diagonal.

The analysis stores one cells x cells matrix per plane, 3.9 GB over the 561
planes, of which the panels read two diagonals.  This script writes those:

``roi_pixel_correlation.npz``
    ``matched`` and ``unmatched``, the two diagonals of the example plane that
    panel H draws in full, and one row per plane of their means for panel I,
    with the plane's depth and genotype.

Like the other scripts here it reads data that is not part of the published
dataset; its output is.

Inputs
------
roi_and_roi_pixel_corr/use_coord/<date>_<num>_<subject>_plane_<n>_roi_vs_roi_pixel_corr.npz
    ``corr_matrix``, 4-pixel ROIs x full ROIs, for one imaging plane.

Usage
-----
    python code/analysis/extract_roi_pixel_correlation.py --dry-run
    python code/analysis/extract_roi_pixel_correlation.py
"""

import argparse
import glob
import os
import sys

import numpy as np

ANALYSIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(ANALYSIS_DIR))
sys.path.insert(0, ANALYSIS_DIR)
from plotting import config  # noqa: E402
# The study's two-photon session list, with the depth each plane sits at
from extract_aud_movement_reliability import (  # noqa: E402
    TWOP_SESSIONS, PLANE_SPACING)


DEFAULT_SOURCE = os.environ.get(
    'LAYER_DIFF_ANALYSIS_ROOT', '/home/timothysit/filmworld-analysis')

CORR_SUBFOLDER = os.path.join('roi_and_roi_pixel_corr', 'use_coord')
OUTPUT_FOLDER = 'roi-pixel-correlation'
OUTPUT_TABLE = 'roi_pixel_correlation.npz'

# The plane panel H draws cell by cell
EXAMPLE = dict(subject='TS023', exp_date='2022-08-16', exp_num='1', plane=9)

SESSION_BY_KEY = {(s['subject'], s['exp_date'], s['exp_num']): s
                  for s in TWOP_SESSIONS}


def parse_filename(path):
    """Session and plane out of `<date>_<num>_<subject>_plane_<n>_...npz`."""
    parts = os.path.basename(path).split('_')
    return dict(exp_date=parts[0], exp_num=parts[1], subject=parts[2],
                plane=int(parts[4]))


def diagonals(path):
    """Matched (diagonal) and mismatched (first off-diagonal) correlations."""
    with np.load(path) as data:
        matrix = data['corr_matrix']
    return np.diag(matrix), np.diag(matrix, 1)


def build(source):
    paths = sorted(glob.glob(os.path.join(source, CORR_SUBFOLDER, '*npz')))
    if not paths:
        raise FileNotFoundError(
            'No correlation matrices found in %s'
            % os.path.join(source, CORR_SUBFOLDER))

    out = {}
    rows = dict(subject=[], exp_date=[], exp_num=[], plane=[], genotype=[],
                depth_rel_surface=[], mean_matched=[], mean_unmatched=[])
    skipped = 0

    for path in paths:
        info = parse_filename(path)
        session = SESSION_BY_KEY.get(
            (info['subject'], info['exp_date'], info['exp_num']))
        if session is None:
            # Planes from sessions outside the published set
            skipped += 1
            continue

        matched, unmatched = diagonals(path)

        if all(info[key] == EXAMPLE[key] for key in EXAMPLE):
            out['example_matched'] = matched
            out['example_unmatched'] = unmatched
            out['example_id'] = '%s_%s_%s_plane_%d' % (
                info['subject'], info['exp_date'], info['exp_num'], info['plane'])

        rows['subject'].append(info['subject'])
        rows['exp_date'].append(info['exp_date'])
        rows['exp_num'].append(info['exp_num'])
        rows['plane'].append(info['plane'])
        rows['genotype'].append(session['genotype'])
        rows['depth_rel_surface'].append(
            session['starting_depth_rel_surface'] + info['plane'] * PLANE_SPACING)
        rows['mean_matched'].append(np.nanmean(matched))
        rows['mean_unmatched'].append(np.nanmean(unmatched))

    if 'example_matched' not in out:
        raise FileNotFoundError(
            'Example plane %s not found in %s' % (EXAMPLE, source))

    print('  %d planes kept, %d skipped as outside the published sessions'
          % (len(rows['plane']), skipped))
    out.update({key: np.array(value) for key, value in rows.items()})
    return out


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', default=DEFAULT_SOURCE,
                        help='analysis output tree (default: %(default)s)')
    parser.add_argument('--dest', default=config.data_path(OUTPUT_FOLDER),
                        help='where to write the output (default: %(default)s)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    if args.dry_run:
        print('  would write %s' % os.path.join(args.dest, OUTPUT_TABLE))
        return

    data = build(args.source)
    os.makedirs(args.dest, exist_ok=True)
    path = os.path.join(args.dest, OUTPUT_TABLE)
    np.savez_compressed(path, **data)
    print('  wrote %s (%.2f MB)' % (path, os.path.getsize(path) / 1e6))


if __name__ == '__main__':
    main()
