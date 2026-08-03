"""
Figure 5A: schematic of cross-validated PCA (cvPCA).

Two repeats of the same stimulus sequence are each projected onto principal
components, and the resulting components are compared across repeats: a
component that is genuinely driven by the stimulus gives matching traces on both
repeats, while one dominated by noise does not.  The three inset traces are real
cvPC projections from one session, showing that agreement falling away from the
first component to the twentieth.

Inputs
------
single-roi-pixel-cvPCA-use-coord-noNoiseLimit/TS021_2022-08-24_exp_2_*.npz
    The cvPC projections of each repeat for the session drawn in the insets.

Usage
-----
    python -m plotting.figure_5a
"""

import glob
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import sciplotlib.style as splstyle

from . import config


CVPCA_FOLDER = config.data_path('single-roi-pixel-cvPCA-use-coord-noNoiseLimit')
EXAMPLE_SESSION = 'TS021_2022-08-24_exp_2'

REPEAT_COLORS = {'train': 'pink', 'test': 'lightblue'}

# The components drawn in the insets, and where each inset sits in the figure
INSETS = [
    dict(component=0, label=r'$cvPC_1$', rect=[0.7, 0.7, 0.2, 0.1],
         label_y=0.9, arrow_y=0.8),
    dict(component=1, label=r'$cvPC_2$', rect=[0.7, 0.5, 0.2, 0.1],
         label_y=0.65, arrow_y=0.55),
    dict(component=19, label=r'$cvPC_{20}$', rect=[0.7, 0.2, 0.2, 0.1],
         label_y=0.25, arrow_y=0.2),
]

# Where the arrows fan out from, for each repeat
ARROW_ORIGIN = {'train': (0.55, 0.7), 'test': (0.55, 0.175)}

# The data blocks: (x, y, width, height) and which repeat they belong to
DATA_BLOCKS = [
    ((0.0, 0.5, 0.15, 0.4), 'train'),
    ((0.0, 0.0, 0.15, 0.4), 'test'),
    ((0.4, 0.6, 0.15, 0.2), 'train'),
    ((0.4, 0.075, 0.15, 0.2), 'test'),
]


def load_projections():
    """The cvPC projections of both repeats for the example session."""
    pattern = os.path.join(CVPCA_FOLDER, '%s*.npz' % EXAMPLE_SESSION)
    paths = glob.glob(pattern)
    if len(paths) != 1:
        raise FileNotFoundError(
            'Expected one file matching %s, found %d\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (pattern, len(paths), config.DATA_ROOT))

    with np.load(paths[0]) as data:
        # The first repeat pair; the projection axes are (repeat, time,
        # component)
        return {'train': data['vid_train_projection_per_repeat'][0],
                'test': data['vid_test_projection_per_repeat'][0]}


def plot_figure(save=True):
    projections = load_projections()

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(6, 6)

        for (x, y, width, height), repeat in DATA_BLOCKS:
            ax.add_patch(mpl.patches.Rectangle(
                (x, y), width, height, color=REPEAT_COLORS[repeat]))

        # Labels are offset from the edges of their own block in points, so the
        # caption under Repeat 1 keeps clear of the title over Repeat 2
        for (x, y, width, height), repeat in DATA_BLOCKS[:2]:
            title = 'Repeat 1' if repeat == 'train' else 'Repeat 2'
            ax.annotate(title, xy=(x + width / 2, y + height),
                        xytext=(0, 6), textcoords='offset points',
                        ha='center', va='bottom')
            ax.annotate('Stimulus and time', xy=(x + width / 2, y),
                        xytext=(0, -6), textcoords='offset points',
                        ha='center', va='top')
            ax.annotate('Neurons', xy=(x, y + height / 2), xytext=(-6, 0),
                        textcoords='offset points', rotation=90,
                        ha='right', va='center')

        ax.text(0.5, 0.7, 'PC', size=11, ha='center')

        # One projection arrow per repeat, into its principal components
        for repeat, y in [('test', 0.17), ('train', 0.7)]:
            ax.text(0.275, y, 'Projection', ha='center', va='center', size=12,
                    bbox=dict(boxstyle='rarrow,pad=0.3',
                              fc=REPEAT_COLORS['train'], ec='white', lw=1))

        # Both repeats fan out to each of the drawn components
        for repeat, origin in ARROW_ORIGIN.items():
            for inset in INSETS:
                ax.annotate('', xy=(0.725, inset['arrow_y']), xycoords='data',
                            xytext=origin,
                            arrowprops=dict(facecolor=REPEAT_COLORS[repeat]),
                            clip_on=False, zorder=100)

        for inset in INSETS:
            ax.text(0.75, inset['label_y'], inset['label'], zorder=200)
            inset_ax = fig.add_axes(inset['rect'], zorder=0)
            for repeat, color in [('train', 'red'), ('test', 'lightblue')]:
                inset_ax.plot(projections[repeat][:, inset['component']],
                              color=color,
                              alpha=0.5 if repeat == 'train' else 1)
            inset_ax.spines['left'].set_visible(False)
            inset_ax.spines['bottom'].set_visible(False)
            inset_ax.set_xticks([])
            inset_ax.set_yticks([])

        ax.text(0.8, 0.4, '...', rotation=90, size=20)

        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_ylim([0, 1])

    if save:
        config.save_fig(fig, name='figure_5a_cvpca_schematic',
                        subfolder='figure_5')

    return fig


def main():
    plot_figure()


if __name__ == '__main__':
    main()
