"""
Build the intermediate behind Figure S3A from the raw Neuropixels recording.

Figure S3A draws the spontaneous period of one Neuropixels recording, which
means binning that session's spike times.  This script does that once and writes
a small npz, so the panel reproduces without the raw recording.

Like ``extract_example_vis_raster.py`` it reads data that is not part of the
published dataset; its output is.

Inputs, from the raw Neuropixels folder
---------------------------------------
<exp>_spikeTimes.npy, <exp>_spikeCluster.npy, <exp>_neuronCluster.npy
    Spike times and the cluster each belongs to, and the clusters that count as
    neurons.
<exp>_stimOnTimes.npy
    Stimulus onsets, used to find the gap that is the spontaneous period.
<exp>_motionSVD.npy, <exp>_motionSVDTime.npy
    Videographic motion, resampled onto the same bins as the activity.
<exp>_depth.npy
    Each neuron's depth relative to the layer 4 boundary.

Usage
-----
    python code/analysis/extract_example_npx_raster.py --dry-run
    python code/analysis/extract_example_npx_raster.py
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plotting import config  # noqa: E402


DEFAULT_SOURCE = os.environ.get(
    'LAYER_DIFF_NPX_RAW', '/home/timothysit/neuropixelsFilmworldData')

OUTPUT_FOLDER = 'example-npx-raster'
EXAMPLE_EXP = 'AL032_2020-03-05'

# The activity is binned at the same 1.2 s the motion is resampled to
RESAMPLE_TIME_BIN = 1.2

# The spontaneous period is the first gap between stimuli longer than this, with
# the first few seconds dropped so the previous stimulus has died away
MIN_SPONT_GAP = 60
SPONT_START_OFFSET = 6


def load(source, exp_id, name):
    return np.load(os.path.join(source, '%s_%s.npy' % (exp_id, name)))


def bin_spikes(time_bins, neuron_clusters, spike_times, spike_clusters):
    """
    Spike counts per neuron in each bin.

    The original passes ``smooth_method='None'``, so no smoothing kernel is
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


def extract(source, exp_id):
    """Reduce one raw recording to the spontaneous-period arrays S3A draws."""
    print('Reading %s from %s' % (exp_id, source))
    depth = load(source, exp_id, 'depth').flatten()
    motion_svd = load(source, exp_id, 'motionSVD')
    motion_time = load(source, exp_id, 'motionSVDTime').flatten()
    neuron_clusters = load(source, exp_id, 'neuronCluster').flatten()
    spike_times = load(source, exp_id, 'spikeTimes').flatten()
    spike_clusters = load(source, exp_id, 'spikeCluster').flatten()
    stim_on = load(source, exp_id, 'stimOnTimes').flatten()

    # The spontaneous period sits in the first long gap between stimuli
    gap = int(np.where(np.diff(stim_on) > MIN_SPONT_GAP)[0][0])
    spont_start = stim_on[gap] + SPONT_START_OFFSET
    spont_end = stim_on[gap + 1]

    start_idx = int(np.argmin(np.abs(motion_time - spont_start)))
    end_idx = int(np.argmin(np.abs(motion_time - spont_end)))
    time_bins = np.arange(motion_time[start_idx], motion_time[end_idx - 1],
                          RESAMPLE_TIME_BIN)

    # The sign of a singular vector is arbitrary; orient it so the largest
    # excursion is positive, as the original does
    if motion_svd[np.argmax(np.abs(motion_svd[:, 0])), 0] < 0:
        motion_svd = -motion_svd
    motion_svd_1 = np.interp(time_bins, motion_time, motion_svd[:, 0])

    activity = bin_spikes(time_bins, neuron_clusters, spike_times,
                          spike_clusters)
    print('  %d neurons over %d bins of %g s (%.0f s of spontaneous activity)'
          % (activity.shape[1], activity.shape[0], RESAMPLE_TIME_BIN,
             time_bins[-1] - time_bins[0]))

    return dict(exp_id=exp_id, time_bins=time_bins, activity=activity,
                motion_svd_1=motion_svd_1, depth=depth,
                resample_time_bin=RESAMPLE_TIME_BIN)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', default=DEFAULT_SOURCE,
                        help='raw Neuropixels folder (default: %(default)s)')
    parser.add_argument('--dest', default=config.data_path(OUTPUT_FOLDER),
                        help='where to write the npz (default: %(default)s)')
    parser.add_argument('--exp-id', default=EXAMPLE_EXP)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=True)
    session = extract(args.source, args.exp_id)
    path = os.path.join(args.dest, '%s_npx_raster.npz' % args.exp_id)
    if args.dry_run:
        print('  would write %s' % path)
        return
    np.savez_compressed(path, **session)
    print('  wrote %s (%.1f MB)' % (path, os.path.getsize(path) / 1e6))


if __name__ == '__main__':
    main()
