"""
Build the intermediates behind Figure S6A-B: visual responses in the ephys data.

Each unit's response to the videos is stored per recording as a repeats x units
x videos x time array, twice over: once in raw firing rate and once z-scored.
The panels pool the units of all eight recordings, drop the narrow-spiking ones,
split the rest by depth, and reduce each to one trace per unit.  This script
does that once and writes the result.

``npx_vis_response.npz``
    The two layer rasters -- units x time, averaged over videos and repeats,
    units sorted by their mean response -- and each unit's post-minus-pre-onset
    response, in both quantifications.

Like the other scripts here it reads data that is not part of the published
dataset; its output is.

Note on the two quantifications.  Figure S6 does not use one consistently.
Panel A is drawn from the raw firing rate, in which the visual response is
larger in L5; panels B and C are drawn from the z-scored rate, in which it is
larger in L2/3, which is what the legend and the paper report.  Both are written
here so that the panel can be redrawn either way; see the note in
``code/plotting/figure_s6.py``.

Inputs
------
neuropixel-filmworld/aud-vid-components/<exp>_aud_vid_components.npz
    ``vid_component_per_repeat``, repeats x units x videos x time, z-scored.
    The first video slot is the no-video condition and is dropped.
neuropixel-filmworld/aud-vid-components/FiringRate/<exp>_aud_vid_components.npz
    The same, in spikes per second.
neuropixel-filmworld/npx_filmworld_waveform_stat.csv
    Spike waveform statistics, used to drop narrow-spiking units.
neuropixelsFilmworldData/<exp>_depth.npy
    Each unit's depth relative to the layer 4 boundary.

Usage
-----
    python code/analysis/extract_npx_vis_response.py --dry-run
    python code/analysis/extract_npx_vis_response.py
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
DEFAULT_NPX_RAW = os.environ.get(
    'LAYER_DIFF_NPX_RAW', '/home/timothysit/neuropixelsFilmworldData')

OUTPUT_FOLDER = 'npx-vis-response'
OUTPUT_TABLE = 'npx_vis_response.npz'

# The two stored quantifications of the same decomposition
COMPONENT_FOLDERS = {
    'zscored': os.path.join('neuropixel-filmworld', 'aud-vid-components'),
    'raw_fr': os.path.join('neuropixel-filmworld', 'aud-vid-components',
                           'FiringRate'),
}

# Units narrower than this are putative interneurons
MIN_TROUGH_TO_PEAK = 0.0004

# Depth relative to the layer 4 boundary
L23_MAX_DEPTH = 0
L5_MIN_DEPTH = 190


def recording_ids(npx_raw):
    paths = glob.glob(os.path.join(npx_raw, '*.npy'))
    if not paths:
        raise FileNotFoundError('No .npy files found in %s' % npx_raw)
    return np.unique(['_'.join(os.path.basename(p).split('_')[0:2])
                      for p in paths])


def load_pooled(source, npx_raw, quantification):
    """Every unit of every recording, as units x videos x time."""
    folder = os.path.join(source, COMPONENT_FOLDERS[quantification])
    waveform_df = pd.read_csv(os.path.join(
        source, 'neuropixel-filmworld', 'npx_filmworld_waveform_stat.csv'))

    components, depths, trough_to_peak = [], [], []
    psth_time = None
    for exp_id in recording_ids(npx_raw):
        path = os.path.join(folder, '%s_aud_vid_components.npz' % exp_id)
        with np.load(path) as data:
            # The first video slot is the no-video condition
            component = data['vid_component_per_repeat'][:, :, 1:, :]
            # Average over the repeats of each video
            components.append(np.mean(component, axis=0))
            psth_time = data['psth_time']

        depths.append(np.load(os.path.join(
            npx_raw, '%s_depth.npy' % exp_id)).flatten())
        trough_to_peak.append(waveform_df.loc[
            waveform_df['exp_id'] == exp_id]['trough_to_peak'].values)

    return (np.concatenate(components, axis=0), np.concatenate(depths),
            np.concatenate(trough_to_peak), psth_time)


def split_by_layer(component, depth, trough_to_peak):
    """Drop narrow-spiking units, then split what is left by depth."""
    keep = trough_to_peak > MIN_TROUGH_TO_PEAK
    component, depth = component[keep], depth[keep]
    return {
        'l23': component[depth < L23_MAX_DEPTH],
        'l5': component[depth > L5_MIN_DEPTH],
    }


def build(source, npx_raw):
    out = {}
    for quantification in COMPONENT_FOLDERS:
        component, depth, trough_to_peak, psth_time = load_pooled(
            source, npx_raw, quantification)
        out['psth_time'] = psth_time
        pre_stim = psth_time < 0
        post_stim = psth_time > 0

        for layer, units in split_by_layer(component, depth, trough_to_peak).items():
            # Average over videos, leaving one trace per unit
            traces = np.mean(units, axis=1)
            # Rasters are drawn strongest response first
            order = np.argsort(np.mean(traces, axis=1))[::-1]
            out['%s_raster_%s' % (layer, quantification)] = traces[order, :]
            out['%s_response_%s' % (layer, quantification)] = (
                np.mean(traces[:, post_stim], axis=1)
                - np.mean(traces[:, pre_stim], axis=1))

        print('  %-8s L2/3 %d units (mean response %.4f), '
              'L5 %d units (mean response %.4f)'
              % (quantification,
                 len(out['l23_response_%s' % quantification]),
                 np.mean(out['l23_response_%s' % quantification]),
                 len(out['l5_response_%s' % quantification]),
                 np.mean(out['l5_response_%s' % quantification])))

    return out


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', default=DEFAULT_SOURCE,
                        help='analysis output tree (default: %(default)s)')
    parser.add_argument('--npx-raw', default=DEFAULT_NPX_RAW,
                        help='raw Neuropixels folder (default: %(default)s)')
    parser.add_argument('--dest', default=config.data_path(OUTPUT_FOLDER),
                        help='where to write the output (default: %(default)s)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    exp_ids = recording_ids(args.npx_raw)
    print('Pooling %d recordings' % len(exp_ids))

    if args.dry_run:
        print('  would write %s' % os.path.join(args.dest, OUTPUT_TABLE))
        return

    data = build(args.source, args.npx_raw)
    os.makedirs(args.dest, exist_ok=True)
    path = os.path.join(args.dest, OUTPUT_TABLE)
    np.savez_compressed(path, **data)
    print('  wrote %s (%.2f MB)' % (path, os.path.getsize(path) / 1e6))


if __name__ == '__main__':
    main()
