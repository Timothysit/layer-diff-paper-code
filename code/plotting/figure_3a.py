"""
Figure 3A: schematic of shared variance component analysis (SVCA).

Neurons are split into two sets and time into training and testing halves.  The
covariance between the two neuron sets is decomposed on the training half, and
the consistency of the resulting components is then measured on the held-out
testing half.

This panel is a drawing rather than a plot: it reads no data.

Usage
-----
    python -m plotting.figure_3a
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import sciplotlib.style as splstyle

from . import config


BLOCK_COLOR = 'gray'
BLOCK_ALPHA = 0.5
LABEL_SIZE = 10        # size of the inner box captions

# The four quadrants: (x, y) of the corner, the label, and whether it is the
# held-out testing half (drawn hatched)
QUADRANTS = [
    (0.0, 0.0, r'$S_1$', False),
    (0.0, 0.5, r'$S_2$', False),
    (0.5, 0.0, r"$S_1'$", True),
    (0.5, 0.5, r"$S_2'$", True),
]

# The two captioned boxes straddling the horizontal split
INNER_BOXES = [
    (0.125, 'Covariance', r'$S_1^\intercal S_2 = U\Sigma V^\intercal$', False),
    (0.625, 'Consistency', r"$S_1'U \cdot S_2'V^\intercal$", True),
]

INNER_SIZE = 0.3


def plot_figure(save=True):
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(4, 4)

        # The data matrix, split into neuron sets (rows) and train/test (columns)
        for x, y, label, is_test in QUADRANTS:
            ax.add_patch(mpl.patches.Rectangle(
                (x, y), 0.5, 0.5, linewidth=0, edgecolor=BLOCK_COLOR,
                facecolor=BLOCK_COLOR, alpha=BLOCK_ALPHA,
                hatch='/' if is_test else None))
            ax.text(x + 0.25, y + 0.25, label, ha='center')

        for x, title, equation, is_test in INNER_BOXES:
            ax.add_patch(mpl.patches.Rectangle(
                (x, 0.5 - INNER_SIZE / 2), INNER_SIZE, INNER_SIZE, linewidth=0,
                edgecolor='black' if is_test else BLOCK_COLOR,
                facecolor=BLOCK_COLOR, alpha=1,
                hatch='/' if is_test else None))
            for text, offset in [(title, 0.05), (equation, -0.05)]:
                ax.text(x + INNER_SIZE / 2, 0.5 + offset, text,
                        va='center', ha='center', color='white',
                        size=LABEL_SIZE)

        # Covariance on the training half gives the components tested on the right
        ax.add_patch(mpl.patches.Arrow(0.425, 0.5, 0.2, 0, width=0.2))

        ax.text(-0.1, 0.5, 'Neuron', rotation=90, va='center')
        ax.text(-0.05, 0.25, 'Set 1', rotation=90, va='center')
        ax.text(-0.05, 0.75, 'Set 2', rotation=90, va='center')
        ax.text(0.25, -0.05, 'Train', ha='center')
        ax.text(0.75, -0.05, 'Test', ha='center')
        ax.text(0.5, -0.1, 'Time', ha='center')

        # Lines splitting the four quadrants, inset so they do not overhang
        ax.plot([0.5, 0.5], [0.005, 0.995], color='black')
        ax.plot([0.005, 0.995], [0.5, 0.5], color='black')

        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])

    if save:
        config.save_fig(fig, name='figure_3a_svca_schematic',
                        subfolder='figure_3')

    return fig


def main():
    plot_figure()


if __name__ == '__main__':
    main()
