"""
Figure S4A-B: motion energy against the motion energy predicted from activity.

(A) For an example layer 2/3 recording, the observed motion energy over part of
    the spontaneous period, the motion energy predicted from neural activity on
    time held out of the fit, and the prediction obtained after shifting the
    activity in time so it can no longer track the movement.
(B) The same for an example layer 5 recording.

The shifted trace is the control: a prediction that survived the shift would be
tracking something slower than movement.

Inputs
------
example-movement-regression/*.npz
    Observed, predicted and shifted traces for the two example recordings,
    written by ``code/analysis/extract_movement_regression_examples.py``.

Usage
-----
    python -m plotting.figure_s4ab
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import sciplotlib.style as splstyle

from . import config


TRACES_FOLDER = config.data_path('example-movement-regression')

# Time bins drawn, out of the whole spontaneous period
WINDOW = (150, 420)

# Length of the scale bar, in time bins; at the 1.2 s bins used here that is 24 s
SCALE_BAR_BINS = 20

SHIFTED_ALPHA = 0.5
LINE_WIDTH = 1.5

# Each panel was given its own vertical range and label placement
Y_LIMITS = {'A': (-1.5, 2.5), 'B': (-1, 2.5)}
LABEL_X = {'A': 0.1, 'B': 0.0}
AXIS_LABEL_Y = {'A': 0.15, 'B': 0.0}

# None means the layer's own colour.  Listed in the order the labels read; the
# prediction is drawn first so the observed trace sits over it, and the shifted
# trace goes on top of both.
TRACES = [
    ('observed', 'Observed', 'black'),
    ('predicted', 'Predicted', None),
    ('shifted', 'Shifted', 'gray'),
]
DRAW_ORDER = ['predicted', 'observed', 'shifted']


def load_examples():
    """The example recordings, in panel order."""
    paths = sorted(glob.glob(os.path.join(TRACES_FOLDER, '*.npz')))
    if len(paths) == 0:
        raise FileNotFoundError(
            'No npz files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.  To rebuild them '
            'from the raw recordings, run '
            'code/analysis/extract_movement_regression_examples.py.'
            % (TRACES_FOLDER, config.DATA_ROOT))

    examples = []
    for path in paths:
        with np.load(path, allow_pickle=True) as data:
            examples.append({key: data[key] for key in data.files})
    return sorted(examples, key=lambda e: str(e['panel']))


def plot_panel(example, save=True):
    """Panel A or B: the three traces of one example recording."""
    panel = str(example['panel'])
    genotype = str(example['genotype'])
    time_bin = float(example['time_bin'])

    for key in ['predicted', 'shifted']:
        print('Figure S4%s %s: r = %.3f between observed and %s'
              % (panel, config.GENOTYPE_TO_LAYER[genotype],
                 np.corrcoef(example['observed'], example[key])[0, 1], key))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(6, 3)

        colors = {key: (config.GENOTYPE_COLORS[genotype] if color is None
                        else color) for key, _, color in TRACES}
        for key in DRAW_ORDER:
            ax.plot(example[key], color=colors[key], lw=LINE_WIDTH,
                    alpha=SHIFTED_ALPHA if key == 'shifted' else 1)

        y_min, y_max = Y_LIMITS[panel]
        ax.set_xlim(list(WINDOW))
        ax.set_ylim([y_min, y_max])
        ax.set_yticks([])
        ax.set_xticks([])
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_visible(False)

        # An L of scale bars: one unit of motion energy up, and a span of time
        # across
        left = WINDOW[0] - 1
        ax.plot([left, left], [-1, 0], color='black', clip_on=False, lw=1)
        ax.plot([left, left + SCALE_BAR_BINS], [-1, -1], color='black',
                clip_on=False, lw=1)
        ax.text(left, -1.2, '%d s' % round(SCALE_BAR_BINS * time_bin), size=5)
        ax.text(-0.02, AXIS_LABEL_Y[panel], 'Motion energy \n (1 a.u.)',
                transform=ax.transAxes, rotation=90, size=5, ha='center')

        for n, (key, label, _) in enumerate(TRACES):
            ax.text(LABEL_X[panel], 0.9 - n * 0.1, label, color=colors[key],
                    size=11, transform=ax.transAxes)

    if save:
        config.save_fig(fig, name='figure_s4%s_movement_regression_example_%s'
                                  % (panel.lower(), genotype),
                        subfolder='figure_s4')

    return fig


def main():
    for example in load_examples():
        plot_panel(example)


if __name__ == '__main__':
    main()
