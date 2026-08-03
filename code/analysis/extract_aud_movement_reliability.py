"""
Build the intermediate behind Figure S5D: how reliable sound-evoked movement is.

The sounds are played several times each, so a startle that the sound genuinely
drives should look the same on every repeat.  Panel D quantifies that as the
mean pairwise correlation of the movement traces across repeats, and asks
whether it differs between the electrophysiology rig and the two-photon rig.

The two modalities are quantified in their own analyses and stored apart:

* Two-photon.  The movement singular value decomposition is split into the
  component driven by the sounds and the component driven by the videos; the
  reliability of the first movement dimension is stored per session in
  ``svd0_corr_per_aud``, one value per sound.  Those files are 120 MB apiece --
  6 GB over the 51 sessions -- and the panel reads seven numbers from each.
* Electrophysiology.  One csv per recording, one row per sound, holding the same
  correlation in ``motion_audCorr``.

This script reduces both to one small table, one row per recording:

``aud_movement_reliability.csv``
    ``modality`` ('twop' or 'ephys'), the recording's identifiers, its genotype
    where there is one, and ``audMovementCorr``, the reliability averaged over
    sounds.  Panel D averages the two-photon sessions within each mouse.

Like the other scripts here it reads data that is not part of the published
dataset; its output is.

Session selection
-----------------
Every two-photon recording of the ten mice below was imaged as a stack of 12
planes 30 um apart, starting either at the cortical surface or at 180 um.  A
session is used only if its planes reach the soma window of its mouse line
(210-270 um for camkii, 420-480 um for rbp4), which keeps all 20 camkii sessions
but drops the 17 rbp4 sessions that start at the surface and stop at 330 um.
Thirty-four sessions remain.

TS040 is not in this list.  It is an rbp4 mouse of the imaging set, but has no
sound-response recording.

Inputs
------
mot-svd-stim-cvPCA/<subject>_<date>_exp_<num>_motion_svd_vid_aud_int_cov_per_repeat.npz
    ``svd0_corr_per_aud``, the across-repeat reliability of the first movement
    dimension, one value per sound.
neuropixel-filmworld/neural-and-movement-aud-reliability/*_aud_corr.csv
    One row per sound: ``motion_audCorr``, the same quantity for the
    Neuropixels recordings.

Usage
-----
    python code/analysis/extract_aud_movement_reliability.py --dry-run
    python code/analysis/extract_aud_movement_reliability.py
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
    'LAYER_DIFF_ANALYSIS_ROOT', '/home/timothysit/filmworld-analysis')

TWOP_SUBFOLDER = 'mot-svd-stim-cvPCA'
EPHYS_SUBFOLDER = os.path.join(
    'neuropixel-filmworld', 'neural-and-movement-aud-reliability')

OUTPUT_FOLDER = 'aud-movement-reliability'
OUTPUT_TABLE = 'aud_movement_reliability.csv'

# Imaging geometry, the same for every session of the study
PLANE_SPACING = 30
NUM_IMAGING_PLANES = 12

# This recording has no layer assignment and is left out of the ephys group
EPHYS_EXCLUDED = 'AL036_2020-02-25'

# Sound 0 is the no-sound condition
EPHYS_NO_SOUND = 0

# Every two-photon filmworld recording of the ten mice with a sound-response
# analysis.  ``starting_depth_rel_surface`` is the depth of plane 0; the
# selection below is what turns this into the 34 sessions the panel uses.
TWOP_SESSIONS = [
    dict(subject='TS020', exp_date='2022-07-04', exp_num='2', genotype='rbp4',
         starting_depth_rel_surface=0),
    dict(subject='TS020', exp_date='2022-07-04', exp_num='3', genotype='rbp4',
         starting_depth_rel_surface=180),
    dict(subject='TS020', exp_date='2022-07-04', exp_num='4', genotype='rbp4',
         starting_depth_rel_surface=0),
    dict(subject='TS020', exp_date='2022-07-04', exp_num='5', genotype='rbp4',
         starting_depth_rel_surface=180),
    dict(subject='TS020', exp_date='2022-07-05', exp_num='1', genotype='rbp4',
         starting_depth_rel_surface=180),
    dict(subject='TS020', exp_date='2022-07-05', exp_num='2', genotype='rbp4',
         starting_depth_rel_surface=0),
    dict(subject='TS020', exp_date='2022-07-05', exp_num='3', genotype='rbp4',
         starting_depth_rel_surface=180),
    dict(subject='TS020', exp_date='2022-07-05', exp_num='4', genotype='rbp4',
         starting_depth_rel_surface=0),
    dict(subject='TS021', exp_date='2022-08-24', exp_num='1', genotype='camkii',
         starting_depth_rel_surface=0),
    dict(subject='TS021', exp_date='2022-08-24', exp_num='2', genotype='camkii',
         starting_depth_rel_surface=180),
    dict(subject='TS021', exp_date='2022-08-24', exp_num='3', genotype='camkii',
         starting_depth_rel_surface=0),
    dict(subject='TS021', exp_date='2022-08-24', exp_num='4', genotype='camkii',
         starting_depth_rel_surface=180),
    dict(subject='TS022', exp_date='2022-08-03', exp_num='1', genotype='rbp4',
         starting_depth_rel_surface=180),
    dict(subject='TS022', exp_date='2022-08-03', exp_num='2', genotype='rbp4',
         starting_depth_rel_surface=0),
    dict(subject='TS022', exp_date='2022-08-03', exp_num='3', genotype='rbp4',
         starting_depth_rel_surface=180),
    dict(subject='TS022', exp_date='2022-08-03', exp_num='4', genotype='rbp4',
         starting_depth_rel_surface=0),
    dict(subject='TS022', exp_date='2022-08-05', exp_num='1', genotype='rbp4',
         starting_depth_rel_surface=0),
    dict(subject='TS022', exp_date='2022-08-05', exp_num='2', genotype='rbp4',
         starting_depth_rel_surface=180),
    dict(subject='TS022', exp_date='2022-08-05', exp_num='3', genotype='rbp4',
         starting_depth_rel_surface=0),
    dict(subject='TS022', exp_date='2022-08-05', exp_num='4', genotype='rbp4',
         starting_depth_rel_surface=180),
    dict(subject='TS023', exp_date='2022-08-16', exp_num='1', genotype='rbp4',
         starting_depth_rel_surface=180),
    dict(subject='TS023', exp_date='2022-08-16', exp_num='2', genotype='rbp4',
         starting_depth_rel_surface=0),
    dict(subject='TS023', exp_date='2022-08-16', exp_num='3', genotype='rbp4',
         starting_depth_rel_surface=180),
    dict(subject='TS023', exp_date='2022-08-16', exp_num='4', genotype='rbp4',
         starting_depth_rel_surface=0),
    dict(subject='TS023', exp_date='2022-08-17', exp_num='1', genotype='rbp4',
         starting_depth_rel_surface=0),
    dict(subject='TS023', exp_date='2022-08-17', exp_num='2', genotype='rbp4',
         starting_depth_rel_surface=180),
    dict(subject='TS023', exp_date='2022-08-21', exp_num='2', genotype='rbp4',
         starting_depth_rel_surface=0),
    dict(subject='TS023', exp_date='2022-08-21', exp_num='3', genotype='rbp4',
         starting_depth_rel_surface=180),
    dict(subject='TS023', exp_date='2022-08-21', exp_num='4', genotype='rbp4',
         starting_depth_rel_surface=0),
    dict(subject='TS026', exp_date='2022-11-21', exp_num='1', genotype='camkii',
         starting_depth_rel_surface=0),
    dict(subject='TS026', exp_date='2022-11-21', exp_num='2', genotype='camkii',
         starting_depth_rel_surface=180),
    dict(subject='TS026', exp_date='2022-11-21', exp_num='3', genotype='camkii',
         starting_depth_rel_surface=0),
    dict(subject='TS026', exp_date='2022-11-21', exp_num='4', genotype='camkii',
         starting_depth_rel_surface=180),
    dict(subject='TS027', exp_date='2022-11-25', exp_num='1', genotype='camkii',
         starting_depth_rel_surface=0),
    dict(subject='TS027', exp_date='2022-11-25', exp_num='2', genotype='camkii',
         starting_depth_rel_surface=180),
    dict(subject='TS027', exp_date='2022-11-25', exp_num='3', genotype='camkii',
         starting_depth_rel_surface=0),
    dict(subject='TS027', exp_date='2022-11-25', exp_num='4', genotype='camkii',
         starting_depth_rel_surface=180),
    dict(subject='TS032', exp_date='2023-04-23', exp_num='6', genotype='camkii',
         starting_depth_rel_surface=0),
    dict(subject='TS032', exp_date='2023-04-23', exp_num='7', genotype='camkii',
         starting_depth_rel_surface=180),
    dict(subject='TS034', exp_date='2023-05-21', exp_num='1', genotype='rbp4',
         starting_depth_rel_surface=0),
    dict(subject='TS034', exp_date='2023-05-21', exp_num='2', genotype='rbp4',
         starting_depth_rel_surface=180),
    dict(subject='TS034', exp_date='2023-05-21', exp_num='3', genotype='rbp4',
         starting_depth_rel_surface=0),
    dict(subject='TS034', exp_date='2023-05-21', exp_num='4', genotype='rbp4',
         starting_depth_rel_surface=180),
    dict(subject='TS035', exp_date='2023-06-10', exp_num='1', genotype='camkii',
         starting_depth_rel_surface=180),
    dict(subject='TS035', exp_date='2023-06-10', exp_num='2', genotype='camkii',
         starting_depth_rel_surface=0),
    dict(subject='TS035', exp_date='2023-06-10', exp_num='3', genotype='camkii',
         starting_depth_rel_surface=180),
    dict(subject='TS035', exp_date='2023-06-10', exp_num='5', genotype='camkii',
         starting_depth_rel_surface=0),
    dict(subject='TS037', exp_date='2023-07-15', exp_num='2', genotype='rbp4',
         starting_depth_rel_surface=0),
    dict(subject='TS037', exp_date='2023-07-15', exp_num='3', genotype='rbp4',
         starting_depth_rel_surface=180),
    dict(subject='TS037', exp_date='2023-07-15', exp_num='4', genotype='rbp4',
         starting_depth_rel_surface=0),
    dict(subject='TS037', exp_date='2023-07-15', exp_num='5', genotype='rbp4',
         starting_depth_rel_surface=180),
]


def reaches_soma_window(session):
    """Whether this session's imaging planes cover its mouse line's somata."""
    depths = (session['starting_depth_rel_surface']
              + np.arange(NUM_IMAGING_PLANES) * PLANE_SPACING)
    depth_min, depth_max = config.LAYER_DEPTH_RANGE[session['genotype']]
    return bool(np.any((depths >= depth_min) & (depths <= depth_max)))


def selected_sessions():
    return [s for s in TWOP_SESSIONS if reaches_soma_window(s)]


def twop_filename(session):
    return ('%s_%s_exp_%s_motion_svd_vid_aud_int_cov_per_repeat.npz'
            % (session['subject'], session['exp_date'], session['exp_num']))


def load_twop(source):
    """One row per selected two-photon session."""
    folder = os.path.join(source, TWOP_SUBFOLDER)
    rows = []
    for session in selected_sessions():
        path = os.path.join(folder, twop_filename(session))
        if not os.path.exists(path):
            raise FileNotFoundError('Missing %s' % path)
        with np.load(path) as data:
            reliability = float(np.mean(data['svd0_corr_per_aud']))
        rows.append(dict(modality='twop', genotype=session['genotype'],
                         subject=session['subject'],
                         exp_date=session['exp_date'],
                         exp_num=session['exp_num'],
                         audMovementCorr=reliability))
    return pd.DataFrame(rows)


def load_ephys(source):
    """One row per Neuropixels recording."""
    folder = os.path.join(source, EPHYS_SUBFOLDER)
    paths = sorted(glob.glob(os.path.join(folder, '*_aud_corr.csv')))
    if not paths:
        raise FileNotFoundError('No aud_corr csv files found in %s' % folder)

    df = pd.concat([pd.read_csv(x) for x in paths])
    df = df.loc[(df['audio'] != EPHYS_NO_SOUND) & (df['expID'] != EPHYS_EXCLUDED)]
    grouped = df.groupby('expID')['motion_audCorr'].mean().reset_index()

    return pd.DataFrame(dict(
        modality='ephys',
        genotype='',
        subject=[x.split('_')[0] for x in grouped['expID']],
        exp_date=[x.split('_')[1] for x in grouped['expID']],
        exp_num='',
        audMovementCorr=grouped['motion_audCorr'].values,
    ))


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

    sessions = selected_sessions()
    print('Two-photon: %d of %d sessions reach their soma window'
          % (len(sessions), len(TWOP_SESSIONS)))

    if args.dry_run:
        print('  would write %s' % os.path.join(args.dest, OUTPUT_TABLE))
        return

    df = pd.concat([load_twop(args.source), load_ephys(args.source)],
                   ignore_index=True)

    os.makedirs(args.dest, exist_ok=True)
    path = os.path.join(args.dest, OUTPUT_TABLE)
    df.to_csv(path, index=False)
    print('  wrote %s (%d rows: %d two-photon sessions, %d ephys recordings)'
          % (path, len(df),
             int((df['modality'] == 'twop').sum()),
             int((df['modality'] == 'ephys').sum())))


if __name__ == '__main__':
    main()
