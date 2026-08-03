"""
Build the intermediates behind Figure S9A from the regression output.

Figure S9A draws, for one example session per layer, the recorded activity
beside the activity predicted by each of the three regression models.  Those
predictions live in per-session npz files of about 80 to 380 MB each, almost all
of which is time the panel never shows, so this script cuts them down to the
window each raster draws and writes a small npz per session.

Like ``extract_example_vis_raster.py`` it reads data that is not part of the
published dataset; its output is.

The neurons are ordered by Rastermap, which is fitted here rather than in the
plotting script, so that the published ordering is fixed in the intermediate.
Rastermap is not seeded, so re-running this script gives a similar but not
identical ordering; the panel is a qualitative illustration and does not depend
on the exact sort.

Inputs, from the regression output folder
-----------------------------------------
regression_results/<exp>_regression_results.npz
    ``Y``, the z-scored activity the models were fitted to (time x neuron), and
    ``Y_test_hat``, the held-out prediction of each of the three models
    (model x time x neuron), in the order visual, movement, visual + movement.
<genotype>_<exp>_regression_roi_pixel.npz
    The recording the regression was run on, read for the time base of each
    frame and each cell's imaging noise level.

Usage
-----
    python code/analysis/extract_regression_example_rasters.py --dry-run
    python code/analysis/extract_regression_example_rasters.py

Needs Rastermap, which is only used here:

    uv sync --group raster
"""

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plotting import config  # noqa: E402


DEFAULT_SOURCE = os.environ.get(
    'LAYER_DIFF_REGRESSION_RAW', '/home/timsit/Dropbox/layerDiffPaperData')

OUTPUT_FOLDER = 'example-regression-raster'

# The two example sessions, the window of the recording each raster draws, and
# the number of cells kept.  The L2/3 session has five times as many cells as
# the L5 one, so it is cut to the first 1000 that pass the noise threshold in
# order to put the two rows on the same footing.
EXAMPLES = [
    dict(exp_id='TS035_2023-06-10_2', genotype='camkii',
         time_window=[1600, 1650], max_cells=1000),
    dict(exp_id='TS020_2022-07-04_5', genotype='rbp4',
         time_window=[1900, 1950], max_cells=None),
]

# Models, in the order they sit along the first axis of Y_test_hat
MODEL_NAMES = ['vis', 'mov', 'vis_and_mov']

# Rastermap settings, as the original notebook ran them
RASTERMAP_KWARGS = dict(n_PCs=200, n_clusters=100, locality=0.75,
                        time_lag_window=5)


def extract(source, example):
    """Reduce one session's regression output to what the raster draws."""
    exp_id = example['exp_id']
    print('Reading %s from %s' % (exp_id, source))

    result_path = os.path.join(source, 'regression_results',
                               '%s_regression_results.npz' % exp_id)
    recording_paths = glob.glob(os.path.join(
        source, '*%s_regression_roi_pixel.npz' % exp_id))
    if not recording_paths:
        raise FileNotFoundError(
            'No recording file for %s in %s' % (exp_id, source))

    with np.load(recording_paths[0], allow_pickle=True) as recording:
        time = recording['time']
        noise = recording['noise']

    # The same imaging-noise threshold every other panel applies
    cell_index = np.where(noise <= config.NOISE_THRESHOLD)[0]
    if example['max_cells'] is not None:
        cell_index = cell_index[:example['max_cells']]

    time_index = np.where((time >= example['time_window'][0])
                          & (time <= example['time_window'][1]))[0]

    with np.load(result_path, allow_pickle=True) as result:
        # Rastermap is fitted over the whole recording, as the original does,
        # and only then is the drawn window cut out
        activity = result['Y'][:, cell_index].T
        predictions = result['Y_test_hat'][:, :, cell_index]

    from rastermap import Rastermap  # only needed when this script is run

    print('  fitting Rastermap over %d cells x %d frames' % activity.shape)
    isort = Rastermap(**RASTERMAP_KWARGS).fit(activity).isort

    session = dict(
        exp_id=exp_id,
        genotype=example['genotype'],
        time=time[time_index],
        activity=activity[isort, :][:, time_index],
        model_names=np.array(MODEL_NAMES),
    )
    for model_idx, name in enumerate(MODEL_NAMES):
        session['prediction_%s' % name] = \
            predictions[model_idx][time_index, :][:, isort].T

    print('  kept %d cells over %.0f s (%d frames)'
          % (len(cell_index), time[time_index][-1] - time[time_index][0],
             len(time_index)))
    return session


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', default=DEFAULT_SOURCE,
                        help='regression output folder (default: %(default)s)')
    parser.add_argument('--dest', default=config.data_path(OUTPUT_FOLDER),
                        help='where to write the npz (default: %(default)s)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=True)
    for example in EXAMPLES:
        session = extract(args.source, example)
        path = os.path.join(
            args.dest, '%s_%s_regression_raster.npz'
            % (example['genotype'], example['exp_id']))
        if args.dry_run:
            print('  would write %s' % path)
            continue
        np.savez_compressed(path, **session)
        print('  wrote %s (%.1f MB)' % (path, os.path.getsize(path) / 1e6))


if __name__ == '__main__':
    main()
