"""
Build the intermediates behind Figure S8 from the raw Neuropixels recordings.

Figure S8 asks whether the layer differences reported elsewhere in the paper
are explained by L5 units simply firing faster than L2/3 units, so every panel
of it needs each unit's firing rate alongside the metric being questioned.  This
script walks the raw recordings once and writes two small tables, so the panels
reproduce without the 6 GB of spike times behind them.

``ephys_unit_metrics.csv`` -- one row per unit
    Firing rate during the stationary and the movement parts of the spontaneous
    period, correlation with movement over the same period, and the responses to
    video: the rate during video and during blank trials, the rate during video
    split by behavioural state, and the response relative to the pre-stimulus
    baseline expressed both in standard deviations of that baseline and as a
    fraction of its mean.

``ephys_movement_corr_per_time_bin.csv`` -- one row per unit per bin width
    The same correlation with movement, recomputed at each of seven bin widths,
    which is what panels E and F are drawn from.

``twop_cell_counts.csv`` -- one row per two-photon session
    How many cells that session contributed, which panel B puts beside the unit
    counts of the electrophysiology.  This is the one output that does not come
    from the Neuropixels recordings; it is counted off the per-cell sparsity
    tables, which are where the published panel took it from.

Layers are cut by depth relative to the layer 4 boundary, as everywhere else in
the electrophysiology: at or above it is layer 2/3, 190 um or more below it is
layer 5, and the units in between are left out of the panels.

Inputs, from the raw Neuropixels folder
---------------------------------------
<exp>_spikeTimes.npy, <exp>_spikeCluster.npy, <exp>_neuronCluster.npy
    Spike times and the cluster each belongs to, and the clusters that count as
    neurons.
<exp>_stimOnTimes.npy, <exp>_videoID.npy
    Stimulus onsets and which video each trial showed, 0 being a blank trial.
<exp>_psth.npy, <exp>_psthTime.npy
    Trial-aligned activity (time x neuron x trial), used for the video response.
<exp>_motionSVD.npy, <exp>_motionSVDTime.npy
    Videographic motion, resampled onto the bins the activity is counted in.
<exp>_depth.npy
    Each unit's depth relative to the layer 4 boundary.

Usage
-----
    python code/analysis/extract_ephys_firing_rate_table.py --dry-run
    python code/analysis/extract_ephys_firing_rate_table.py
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
    'LAYER_DIFF_NPX_RAW', '/home/timsit/Dropbox/layerDiffPaperData/ephys_data')

DEFAULT_TWOP_SOURCE = os.environ.get(
    'LAYER_DIFF_TWOP_SPARSITY',
    '/home/timsit/Dropbox/layerDiffPaperData/sparsity_results/treves-rolls')

OUTPUT_FOLDER = 'ephys-firing-rate'
UNIT_TABLE = 'ephys_unit_metrics.csv'
TIME_BIN_TABLE = 'ephys_movement_corr_per_time_bin.csv'
TWOP_COUNT_TABLE = 'twop_cell_counts.csv'

# Bin width the per-unit table is built at, and the widths panels E and F sweep
DEFAULT_TIME_BIN = 0.03
TIME_BINS = [0.01, 0.03, 0.1, 0.5, 1, 5, 10]

# Depth relative to the layer 4 boundary, in um
LAYER_DEPTH_RANGE = {
    'L2': [-np.inf, 0],
    'L5': [190, np.inf],
}

# The spontaneous period is the first gap between stimuli longer than this, with
# the first few seconds dropped so the previous stimulus has died away
MIN_SPONT_GAP = 60
SPONT_START_OFFSET = 6

# Bins above this percentile of motion count as movement
MOVEMENT_PERCENTILE = 60

# Trials are called movement trials if the motion over the 4 s of the video sits
# above this percentile of the whole session's motion
STIM_MOVEMENT_PERCENTILE = 60
STIM_WINDOW = 4


def load(source, exp_id, name):
    return np.load(os.path.join(source, '%s_%s.npy' % (exp_id, name)))


def experiment_ids(source):
    """The recordings in the folder, named <subject>_<date>."""
    paths = glob.glob(os.path.join(source, '*.npy'))
    if not paths:
        raise FileNotFoundError('No npy files found in %s' % source)
    return np.sort(np.unique(
        ['_'.join(os.path.basename(x).split('_')[:2]) for x in paths]))


def orient_motion_svd(motion_svd, component=0):
    """
    The sign of a singular vector is arbitrary; orient it so its largest
    excursion is positive, as the original analysis does.
    """
    largest = np.argmax(np.abs(motion_svd[:, component]))
    return -motion_svd if motion_svd[largest, component] < 0 else motion_svd


def bin_spikes(time_bins, neuron_clusters, spike_times, spike_clusters):
    """
    Spike counts per neuron in each bin.

    The original passes ``smooth_method=None``, so no smoothing kernel is
    applied and this is a plain histogram; the extra leading edge reproduces its
    binning exactly.
    """
    bin_width = np.mean(np.diff(time_bins))
    edges = np.concatenate([[time_bins[0] - bin_width], time_bins])

    counts = np.zeros((len(time_bins), len(neuron_clusters)))
    for n, cluster in enumerate(neuron_clusters):
        cluster_spikes = spike_times[spike_clusters == cluster]
        in_window = cluster_spikes[(cluster_spikes >= time_bins[0])
                                   & (cluster_spikes <= time_bins[-1])]
        counts[:, n], _ = np.histogram(in_window, bins=edges)
    return counts


def correlate_rows(activity, motion):
    """Pearson correlation of every unit's binned activity with the motion."""
    activity_centred = activity - activity.mean(axis=0)
    motion_centred = motion - motion.mean()
    numerator = (activity_centred * motion_centred[:, None]).sum(axis=0)
    denominator = np.sqrt((activity_centred ** 2).sum(axis=0)
                          * (motion_centred ** 2).sum())
    return numerator / denominator


def layer_per_unit(depth):
    """Label each unit by its depth relative to the layer 4 boundary."""
    layers = np.repeat('L4', len(depth)).astype(str)
    for layer, (low, high) in LAYER_DEPTH_RANGE.items():
        layers[(depth >= low) & (depth <= high)] = layer
    return layers


def spontaneous_activity(source, exp_id, time_bin):
    """Bin the spontaneous period of one recording, with the motion beside it."""
    motion_svd = orient_motion_svd(load(source, exp_id, 'motionSVD'))
    motion_time = load(source, exp_id, 'motionSVDTime').flatten()
    stim_on = load(source, exp_id, 'stimOnTimes').flatten()

    gap = int(np.where(np.diff(stim_on) > MIN_SPONT_GAP)[0][0])
    spont_start = stim_on[gap] + SPONT_START_OFFSET
    spont_end = stim_on[gap + 1]

    start_idx = int(np.argmin(np.abs(motion_time - spont_start)))
    end_idx = int(np.argmin(np.abs(motion_time - spont_end)))
    spont_bins = motion_time[start_idx:end_idx]
    time_bins = np.arange(spont_bins[0], spont_bins[-1], time_bin)

    motion = np.interp(time_bins, motion_time, motion_svd[:, 0])
    activity = bin_spikes(time_bins,
                          load(source, exp_id, 'neuronCluster').flatten(),
                          load(source, exp_id, 'spikeTimes').flatten(),
                          load(source, exp_id, 'spikeCluster').flatten())
    return time_bins, activity, motion


def video_response(source, exp_id):
    """
    Each unit's response to video, in the several forms Figure S8 draws.

    The pre-stimulus baseline is pooled over trials before its mean and spread
    are taken, so a unit that is silent before every video has one baseline
    rather than one per trial.
    """
    psth = load(source, exp_id, 'psth')            # time x neuron x trial
    psth_time = load(source, exp_id, 'psthTime').flatten()
    video = load(source, exp_id, 'videoID').flatten()
    motion_svd = orient_motion_svd(load(source, exp_id, 'motionSVD'))
    motion_time = load(source, exp_id, 'motionSVDTime').flatten()
    stim_on = load(source, exp_id, 'stimOnTimes').flatten()

    motion = (motion_svd - motion_svd.mean()) / motion_svd.std()

    # How much the animal moved over the video of each trial
    motion_per_trial = np.array([
        np.mean(motion[(motion_time >= onset)
                       & (motion_time <= onset + STIM_WINDOW)])
        for onset in stim_on
    ])
    movement_threshold = np.percentile(motion, STIM_MOVEMENT_PERCENTILE)

    video_trials = np.where(video != 0)[0]
    blank_trials = np.where(video == 0)[0]
    movement_trials = np.where((motion_per_trial >= movement_threshold)
                               & (video != 0))[0]
    stationary_trials = np.where((motion_per_trial < movement_threshold)
                                 & (video != 0))[0]

    post_stim = np.mean(psth[psth_time > 0, :, :], axis=0)   # neuron x trial
    pre_stim = np.mean(psth[psth_time < 0, :, :], axis=0)

    n_cells = psth.shape[1]
    baseline = np.swapaxes(psth[psth_time < 0, :, :], 0, 1).reshape(n_cells, -1)
    baseline_std = baseline.std(axis=1).reshape(-1, 1)
    baseline_mean = baseline.mean(axis=1).reshape(-1, 1)

    return dict(
        fr_during_video=post_stim[:, video_trials].mean(axis=1),
        fr_during_no_video=post_stim[:, blank_trials].mean(axis=1),
        fr_during_video_movement=post_stim[:, movement_trials].mean(axis=1),
        fr_during_video_stationary=post_stim[:, stationary_trials].mean(axis=1),
        fr_zscored=((post_stim - pre_stim) / baseline_std)[:, video_trials]
        .mean(axis=1),
        fr_scaled=((post_stim - pre_stim) / baseline_mean)[:, video_trials]
        .mean(axis=1),
    )


def unit_table(source, exp_ids, time_bin):
    """One row per unit: spontaneous firing rates, movement correlation, video."""
    rows = []
    for exp_id in exp_ids:
        print('  %s' % exp_id)
        time_bins, activity, motion = spontaneous_activity(
            source, exp_id, time_bin)
        bin_width = np.mean(np.diff(time_bins))

        threshold = np.percentile(motion, MOVEMENT_PERCENTILE)
        moving = np.where(motion >= threshold)[0]
        stationary = np.where(motion < threshold)[0]

        exp_rows = pd.DataFrame(dict(
            exp=exp_id,
            layer=layer_per_unit(load(source, exp_id, 'depth').flatten()),
            corr_with_movement=correlate_rows(activity, motion),
            # Total spikes over total time, so the two states are comparable
            # even though they cover different numbers of bins
            fr_during_movement=(activity[moving, :].sum(axis=0)
                                / (bin_width * len(moving))),
            fr_during_stationary=(activity[stationary, :].sum(axis=0)
                                  / (bin_width * len(stationary))),
        ))
        for name, values in video_response(source, exp_id).items():
            exp_rows[name] = values
        rows.append(exp_rows)

    return pd.concat(rows, ignore_index=True)


def time_bin_table(source, exp_ids, time_bins):
    """One row per unit per bin width: the correlation with movement."""
    rows = []
    for time_bin in time_bins:
        print('  bin width %g s' % time_bin)
        for exp_id in exp_ids:
            _, activity, motion = spontaneous_activity(
                source, exp_id, time_bin)
            rows.append(pd.DataFrame(dict(
                exp=exp_id,
                time_bin=time_bin,
                layer=layer_per_unit(load(source, exp_id, 'depth').flatten()),
                corr_with_movement=correlate_rows(activity, motion),
            )))
    return pd.concat(rows, ignore_index=True)


def twop_cell_counts(source):
    """How many cells each two-photon session contributed."""
    paths = sorted(glob.glob(os.path.join(source, '*2p*.csv')))
    if not paths:
        raise FileNotFoundError('No two-photon csv files found in %s' % source)

    df = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    counts = df.groupby(
        ['subject', 'exp_date', 'exp_num', 'genotype']
    ).size().reset_index(name='n_cells')
    return counts


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', default=DEFAULT_SOURCE,
                        help='raw Neuropixels folder (default: %(default)s)')
    parser.add_argument('--twop-source', default=DEFAULT_TWOP_SOURCE,
                        help='per-cell two-photon sparsity tables, counted for '
                             'panel B (default: %(default)s)')
    parser.add_argument('--dest', default=config.data_path(OUTPUT_FOLDER),
                        help='where to write the csvs (default: %(default)s)')
    parser.add_argument('--time-bin', type=float, default=DEFAULT_TIME_BIN,
                        help='bin width for the per-unit table '
                             '(default: %(default)s s)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    exp_ids = experiment_ids(args.source)
    print('Reading %d recordings from %s' % (len(exp_ids), args.source))

    if args.dry_run:
        for name in [UNIT_TABLE, TIME_BIN_TABLE, TWOP_COUNT_TABLE]:
            print('  would write %s' % os.path.join(args.dest, name))
        return

    os.makedirs(args.dest, exist_ok=True)

    print('Per-unit metrics at %g s bins' % args.time_bin)
    units = unit_table(args.source, exp_ids, args.time_bin)
    path = os.path.join(args.dest, UNIT_TABLE)
    units.to_csv(path, index=False)
    print('  wrote %s (%d units, %.1f MB)'
          % (path, len(units), os.path.getsize(path) / 1e6))

    print('Movement correlation over %d bin widths' % len(TIME_BINS))
    per_bin = time_bin_table(args.source, exp_ids, TIME_BINS)
    path = os.path.join(args.dest, TIME_BIN_TABLE)
    per_bin.to_csv(path, index=False)
    print('  wrote %s (%d rows, %.1f MB)'
          % (path, len(per_bin), os.path.getsize(path) / 1e6))

    print('Two-photon cell counts from %s' % args.twop_source)
    counts = twop_cell_counts(args.twop_source)
    path = os.path.join(args.dest, TWOP_COUNT_TABLE)
    counts.to_csv(path, index=False)
    print('  wrote %s (%d sessions)' % (path, len(counts)))


if __name__ == '__main__':
    main()
