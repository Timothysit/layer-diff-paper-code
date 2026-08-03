"""
Build the intermediate behind Figure S4A-B from the raw recordings.

Figure S4A-B shows motion energy next to the motion energy predicted from
neural activity, for one example recording per layer.  Those predictions are not
stored anywhere, so this script re-runs the regression on the two example
sessions and writes the three traces each panel draws.

The regression is the same one the summary panels use: the activity is reduced
to its first 40 principal components, and motion energy is predicted from them
by linear regression, scored on held-out time.  The split is five contiguous
chunks with each held out in turn, so every timepoint is predicted exactly once
and the panels can draw a continuous trace.

The grey trace is the prediction obtained after rolling motion energy backwards
by 40 samples, so neural activity lags behind the movement it is asked to
predict.  At the 1.2 s bins used here that is 48 s, not the 40 s the legend
quotes.

Like the other scripts in this folder it reads raw recordings, which are not
part of the published dataset; its output is.

Inputs, per session, from the raw recording folder
--------------------------------------------------
*roi_pixel_use_coord_combined_plane.nc
    Continuous activity over the whole recording, one row per ROI, with the
    imaging plane each ROI belongs to.
*face.nc
    Videographic motion energy.
*trial_info_processed.csv
    Stimulus onset times, used to find the spontaneous periods.

Usage
-----
    python code/analysis/extract_movement_regression_examples.py --dry-run
    python code/analysis/extract_movement_regression_examples.py

The raw recordings live on smb shares; the two sessions are on different
servers, so each example carries its own mount point.
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import scipy.ndimage as spimage
import xarray as xr
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plotting import config  # noqa: E402


GVFS = '/run/user/1000/gvfs'

OUTPUT_FOLDER = 'example-movement-regression'

# Panel A is the layer 2/3 example, panel B the layer 5 one
EXAMPLES = [
    dict(subject='TS035', exp_date='2023-06-10', exp_num='3', genotype='camkii',
         planes=[1, 2, 3], server='znas.local', panel='A'),
    dict(subject='TS020', exp_date='2022-07-04', exp_num='3', genotype='rbp4',
         planes=[9, 10, 11], server='zinu.local', panel='B'),
]

# Activity is z-scored in windows of this many seconds to correct for drift
ZSCORE_WINDOW = 300

# A gap between stimuli longer than this is a spontaneous period; its first and
# last few seconds are dropped so the neighbouring stimuli have died away
MIN_SPONT_GAP = 60
SPONT_MARGIN = 10

PCA_RANK = 40
SMOOTH_SIGMA = 1
SHIFT_SAMPLES = -40

# The unshifted fit is scored over five held-out chunks and the shifted one over
# ten.  That asymmetry is not deliberate -- the original just left the argument
# off the second call and picked up the default -- but it is what drew the
# published traces, so it is kept.
NUM_CHUNKS = 5
NUM_CHUNKS_SHIFTED = 10


def session_folder(example, source=None):
    if source is not None:
        return os.path.join(source, example['subject'], example['exp_date'],
                            example['exp_num'])
    share = 'smb-share:server=%s,share=subjects' % example['server']
    return os.path.join(GVFS, share, example['subject'], example['exp_date'],
                        example['exp_num'])


def find_one(folder, pattern, exclude=()):
    """The single file in ``folder`` matching ``pattern``."""
    paths = [p for p in glob.glob(os.path.join(folder, pattern))
             if not any(word in os.path.basename(p) for word in exclude)]
    if len(paths) != 1:
        raise FileNotFoundError(
            'Expected exactly one %s in %s, found %d'
            % (pattern, folder, len(paths)))
    return paths[0]


def zscore_windows(signal, time, window_width=ZSCORE_WINDOW):
    """
    Z-score each ROI within consecutive windows of the recording.

    Doing it per window rather than over the whole session keeps slow drift in
    the raw fluorescence from dominating the principal components.
    """
    edges = np.arange(time[0], time[-1], window_width)
    zscored = np.full(np.shape(signal), np.nan)

    for start_idx in np.arange(len(edges) - 1):
        start = edges[start_idx]
        # The last window is stretched to the end rather than left short
        end = time[-1] if start_idx + 1 == len(edges) - 1 else edges[start_idx + 1]
        in_window = np.where((time >= start) & (time <= end))[0]
        block = signal[:, in_window]
        mean = np.mean(block, axis=1).reshape(-1, 1)
        std = np.std(block, axis=1).reshape(-1, 1)
        zscored[:, in_window] = (block - mean) / std

    return zscored


def spontaneous_periods(trial_info):
    """Start and end times of the gaps between stimulus blocks."""
    stim_on = trial_info['stimOnTime'].values
    gaps = np.where(np.diff(stim_on) > MIN_SPONT_GAP)[0]
    return stim_on[gaps] + SPONT_MARGIN, stim_on[gaps + 1] - SPONT_MARGIN


def contiguous_folds(num_samples, num_chunks=NUM_CHUNKS):
    """Indices for holding out each of ``num_chunks`` contiguous blocks."""
    blocks = np.array_split(np.arange(num_samples), num_chunks)
    return [(np.concatenate([b for j, b in enumerate(blocks) if j != i]), blocks[i])
            for i in range(num_chunks)]


def predict_held_out(activity, motion, num_chunks=NUM_CHUNKS):
    """
    Predict motion energy from activity on time held out of the fit.

    Returns the observed and predicted traces, concatenated over folds in
    order, so together they cover the whole spontaneous period once.
    """
    observed, predicted = [], []
    for train_idx, test_idx in contiguous_folds(len(motion), num_chunks):
        components = PCA(n_components=PCA_RANK).fit(activity[train_idx, :])
        model = LinearRegression().fit(
            components.transform(activity[train_idx, :]), motion[train_idx, :])
        observed.append(motion[test_idx, :].flatten())
        predicted.append(
            model.predict(components.transform(activity[test_idx, :])).flatten())
    return np.concatenate(observed), np.concatenate(predicted)


def extract_session(example, source=None):
    """Re-run the regression on one example session and keep its traces."""
    folder = session_folder(example, source)
    print('Reading %s %s %s from %s'
          % (example['subject'], example['exp_date'], example['exp_num'], folder))

    combined = xr.open_dataset(
        find_one(folder, '*roi_pixel_use_coord_combined*.nc', exclude=('aligned',)))
    recording_time = combined['interpolatedTime'].values
    activity = zscore_windows(combined['rawSignal'].values, recording_time)

    face = xr.open_dataset(find_one(folder, '*face*.nc', exclude=('aligned',)))
    motion_energy = face.isel(ROI=0)['motion_energy'].values
    face_time = face['Time'].values
    # Onto the imaging clock, over the part of the video with a positive
    # timestamp
    in_video = face_time >= 0
    motion_resampled = np.interp(recording_time, face_time[in_video],
                                 motion_energy[in_video]).reshape(-1, 1)

    trial_info = pd.read_csv(find_one(folder, '*trial_info_processed.csv'))
    starts, ends = spontaneous_periods(trial_info)
    in_spont = np.concatenate([
        np.where((recording_time > start) & (recording_time < end))[0]
        for start, end in zip(starts, ends)])

    in_layer = np.isin(combined['Plane'].values, example['planes'])
    activity = activity[:, in_spont].T[:, in_layer]
    motion = motion_resampled[in_spont]

    # A handful of ROIs have no signal at all and come through as NaN; they
    # would otherwise stop the PCA
    alive = np.all(np.isfinite(activity), axis=0)
    if not np.all(alive):
        print('  dropping %d cells with no signal' % np.sum(~alive))
        activity = activity[:, alive]

    print('  %d cells over %d planes, %d spontaneous timepoints in %d periods'
          % (activity.shape[1], len(example['planes']), len(motion), len(starts)))

    motion = (motion - np.mean(motion)) / np.std(motion)
    motion = spimage.gaussian_filter1d(motion, sigma=SMOOTH_SIGMA, axis=0)
    activity = spimage.gaussian_filter1d(activity, sigma=SMOOTH_SIGMA, axis=0)

    observed, predicted = predict_held_out(activity, motion)
    # The same fit against motion energy rolled backwards, so activity lags
    _, shifted = predict_held_out(activity, np.roll(motion, SHIFT_SAMPLES),
                                  num_chunks=NUM_CHUNKS_SHIFTED)
    print('  r = %.3f observed vs predicted, %.3f vs shifted'
          % (np.corrcoef(observed, predicted)[0, 1],
             np.corrcoef(observed, shifted)[0, 1]))

    time_bin = float(np.median(np.diff(recording_time)))
    return dict(observed=observed, predicted=predicted, shifted=shifted,
                genotype=example['genotype'], panel=example['panel'],
                time_bin=time_bin, shift_samples=SHIFT_SAMPLES)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', default=None,
                        help='root holding <subject>/<date>/<exp>, if the '
                             'recordings are not on their usual shares')
    parser.add_argument('--dest', default=config.data_path(OUTPUT_FOLDER))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=True)
    for example in EXAMPLES:
        session = extract_session(example, args.source)
        path = os.path.join(args.dest, '%s_%s_%s_movement_regression.npz'
                            % (example['subject'], example['exp_date'],
                               example['exp_num']))
        if args.dry_run:
            print('  would write %s' % path)
            continue
        np.savez_compressed(path, **session)
        print('  wrote %s (%.2f MB)' % (path, os.path.getsize(path) / 1e6))


if __name__ == '__main__':
    main()
