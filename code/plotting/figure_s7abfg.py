"""
Figure S7A-B and S7F-G: what the noise metric and the 4-pixel readout look like.

(A) A low-noise cell of each layer, with the noise metric nu printed against it.
(B) A high-noise cell of each layer, the same way.  Together they show what the
    25% threshold used throughout the paper is actually selecting on.
(F) One L2/3 cell: its Suite2p silhouette in black with the central four pixels
    marked in red, and the two traces that come out of them.
(G) The same for an L5 cell.

Note on the published panel B.  Its two traces are labelled L2/3 and L5, but
both come from TS020, an rbp4 mouse: the upper one is that plane's cell 76, at
nu = 33.91%.  The L2/3 mouse has a cell 76 too, at nu = 37.83%, and that is
almost certainly the one the panel meant.  This script draws the panel the way
its labels read, taking the L2/3 trace from the L2/3 mouse, and writes the
published pairing beside it as `figure_s7b_l23_as_published`.

Inputs
------
noise-example-traces/noise_example_traces.npz
    The four dF/F traces of A and B with their noise levels, and for F and G a
    crop of each cell's Suite2p mask, the same crop marking the central four
    pixels, and the full-ROI and 4-pixel traces.  Written by
    ``code/analysis/extract_noise_example_traces.py``.

Usage
-----
    python -m plotting.figure_s7abfg
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import sciplotlib.style as splstyle

from . import config


EXAMPLE_NPZ = config.data_path('noise-example-traces', 'noise_example_traces.npz')

# The window of each trace in panels A and B, and its scale bars
TRACE_WINDOW = [0, 300]
TIME_SCALE_BAR = 30
SCALE_BAR_ORIGIN = [10, -3]

# The four traces of A and B, and the published variant of B's upper one
NOISE_PANELS = [
    ('a_l23', 'A', 'Layer 2/3'),
    ('a_l5', 'A', 'Layer 5'),
    ('b_l23', 'B', 'Layer 2/3'),
    ('b_l5', 'B', 'Layer 5'),
    ('published_b_l23', 'B', 'Layer 2/3 (as published)'),
]

SILHOUETTE_PANELS = [('f', 'F', 'L2/3'), ('g', 'G', 'L5')]


def load_examples():
    if not os.path.exists(EXAMPLE_NPZ):
        raise FileNotFoundError(
            '%s not found.\nRun code/analysis/extract_noise_example_traces.py, '
            'or unpack the published data into %s.'
            % (EXAMPLE_NPZ, config.DATA_ROOT))
    with np.load(EXAMPLE_NPZ, allow_pickle=True) as npz:
        return {key: npz[key] for key in npz.files}


def plot_noise_trace(data, key, panel, label, save=True):
    """One example cell's dF/F trace, with its noise level printed."""
    trace = data['%s_trace' % key]
    time = data['%s_time' % str(data['%s_plane' % key])]
    noise = float(data['%s_noise' % key])

    print('Figure S7%s %-24s nu = %.2f%%' % (panel, label, noise))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        fig, ax = plt.subplots()
        fig.set_size_inches(12, 1)
        ax.plot(time, trace, color='black')
        ax.text(0.8, 0.93, r'$\nu = %.2f$%%' % noise, transform=ax.transAxes,
                size=16)
        ax.set_xlim(TRACE_WINDOW)

        # Time and dF/F scale bars, drawn below the trace
        x0, y0 = SCALE_BAR_ORIGIN
        ax.plot([x0, x0 + TIME_SCALE_BAR], [y0, y0], color='black')
        ax.plot([x0, x0], [y0, y0 + 1], color='black')
        ax.text(x0 + TIME_SCALE_BAR / 2, y0 - 2.5, '%d s' % TIME_SCALE_BAR,
                ha='center', size=11)
        ax.text(x0 - 20, y0 + 0.5, r'1 $\Delta F/F$', va='center', size=11)

        for side in ['bottom', 'left']:
            ax.spines[side].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])

    if save:
        name = ('figure_s7b_l23_as_published' if key == 'published_b_l23'
                else 'figure_s7%s' % key)
        config.save_fig(fig, name=name, subfolder='figure_s7')

    return fig, ax


def plot_silhouette(data, key, panel, label, save=True):
    """One cell's Suite2p mask with its central four pixels, and both traces."""
    print('Figure S7%s (%s) %s' % (panel, label, data['%s_exp_id' % key]))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        fig = plt.figure(figsize=(8, 2), constrained_layout=True)
        spec = fig.add_gridspec(2, 10)
        mask_ax = fig.add_subplot(spec[0:2, 0:2])
        suite2p_ax = fig.add_subplot(spec[0, 2:])
        four_pixel_ax = fig.add_subplot(spec[1, 2:])

        # The silhouette in black, the four averaged pixels in red on top
        mask_ax.imshow(data['%s_mask' % key], cmap='gray_r', vmin=0, vmax=0.3)
        mask_ax.imshow(data['%s_four_pixel' % key], cmap='bwr', vmin=-1, vmax=1)
        mask_ax.set_xticks([])
        mask_ax.set_yticks([])
        for side in ['top', 'left', 'bottom', 'right']:
            mask_ax.spines[side].set_visible(False)

        crop_width = data['%s_mask' % key].shape[0]
        scale_bar_pixels = float(data['scale_bar_pixels'])
        mask_ax.plot([0, scale_bar_pixels], [crop_width, crop_width],
                     lw=3, color='black', clip_on=False)
        mask_ax.text(scale_bar_pixels / 2, crop_width + 1,
                     '%.0f uM' % float(data['scale_bar_um']),
                     size=11, ha='center', va='top')

        time = data['%s_time' % key]
        suite2p_ax.plot(time, data['%s_suite2p_trace' % key], color='black', lw=1)
        four_pixel_ax.plot(time, data['%s_four_pixel_trace' % key],
                           color='red', lw=1)
        suite2p_ax.sharex(four_pixel_ax)
        suite2p_ax.sharey(four_pixel_ax)

        for ax in [suite2p_ax, four_pixel_ax]:
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ['bottom', 'left']:
                ax.spines[side].set_visible(False)

        four_pixel_ax.plot([0, 100], [-3, -3], lw=2, color='black')
        four_pixel_ax.text(-10, -4, '100 seconds', va='top', ha='left', size=11)
        four_pixel_ax.plot([0, 0], [-3, 7], color='black')
        four_pixel_ax.text(-100, -1, '10 std', size=11, rotation=90)

    if save:
        config.save_fig(fig, name='figure_s7%s_roi_and_four_pixel' % key,
                        subfolder='figure_s7')

    return fig


def main():
    data = load_examples()
    for key, panel, label in NOISE_PANELS:
        plot_noise_trace(data, key, panel, label)
    for key, panel, label in SILHOUETTE_PANELS:
        plot_silhouette(data, key, panel, label)


if __name__ == '__main__':
    main()
