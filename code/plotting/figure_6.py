"""
Figure 6: summary of results, redrawn in code.

L2/3 population activity is lower-dimensional and more strongly modulated by
visual stimuli and by resting-state synchronised fluctuations; L5 more strongly
integrates information about bodily movement.  Each input drives each layer
through an arrow whose width is the strength of the modulation and whose colour
is its sign: red excitation, blue inhibition, red and blue side by side for an
input that does both.

**The published Figure 6 is not this script.** It was drawn by hand in Inkscape
and is kept as it was published in ``figures_static/figure_6_summary.svg``.
This script redraws it so the diagram can be extended -- a new input, a new
layer, a changed arrow -- by editing ``NODES`` and ``CONNECTIONS`` below rather
than redrawing geometry.  Positions are in the pixel frame of the published
image (1438 x 624, y pointing down), so the two can be overlaid.

This panel is a drawing and reads no data.

Usage
-----
    python -m plotting.figure_6
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from . import config


CANVAS_SIZE = (1438, 624)  # (width, height) of the published figure, pixels

LAYER_COLORS = {'camkii': '#4CA1A3', 'rbp4': '#511281'}
SIGN_COLORS = {'excitation': '#FF0000', 'inhibition': '#0000FF'}

LABEL_SIZE = 24
LAYER_LABEL_SIZE = 17

# Arrow widths (shaft width in pixels), by strength of modulation
SHAFT_WIDTH = {'strong': 30, 'medium': 24, 'weak': 14}
HEAD_WIDTH_RATIO = 2.6     # head width relative to the shaft
HEAD_LENGTH_RATIO = 2.2    # head length relative to the shaft

# Text nodes: the inputs, the two layers and their descriptions.
# x, y in pixels of the published image, y down.
NODES = {
    'vision': dict(xy=(160, 62), text='Vision'),
    'movement': dict(xy=(128, 322), text='Movement'),
    'synchrony': dict(xy=(1278, 243), text='Synchronous\nfluctuation'),
    'l23_label': dict(xy=(688, 15), text='Layer 2/3',
                      color=LAYER_COLORS['camkii'], size=LAYER_LABEL_SIZE),
    'l23_code': dict(xy=(698, 224), text='Lower dimensional\ncode'),
    'l5_label': dict(xy=(690, 330), text='Layer 5',
                     color=LAYER_COLORS['rbp4'], size=LAYER_LABEL_SIZE),
    'l5_code': dict(xy=(707, 575), text='Higher dimensional\ncode'),
}

# The neurons of each layer: (x, y) of each triangle's centre, and its size.
# L5 somata are drawn bigger, as in the published figure.
NEURONS = {
    'camkii': dict(centres=[(612, 98), (660, 77), (705, 115), (746, 76)],
                   size=46),
    'rbp4': dict(centres=[(622, 442), (686, 400), (792, 410), (740, 466)],
                 size=64),
}

# One entry per arrow.  `start` and `end` are the tail and the tip, in pixels.
# `sign` is 'excitation', 'inhibition' or 'mixed' (drawn as two half-width
# arrows side by side, red above blue).
CONNECTIONS = [
    dict(source='vision', target='camkii', start=(240, 60), end=(560, 66),
         strength='strong', sign='excitation'),
    dict(source='vision', target='rbp4', start=(245, 95), end=(515, 338),
         strength='medium', sign='mixed'),
    dict(source='movement', target='camkii', start=(275, 268), end=(535, 118),
         strength='medium', sign='mixed'),
    dict(source='movement', target='rbp4', start=(285, 328), end=(578, 465),
         strength='strong', sign='excitation'),
    dict(source='synchrony', target='camkii', start=(1095, 198), end=(815, 34),
         strength='strong', sign='excitation'),
    dict(source='synchrony', target='rbp4', start=(1110, 265), end=(860, 455),
         strength='medium', sign='excitation'),
]

LEGEND_XY = (1287, 540)   # centre of 'Excitation'; 'Inhibition' sits below
LEGEND_SPACING = 58


def arrow_polygon(start, end, shaft_width, head_width, head_length):
    """Vertices of a flat block arrow from `start` to its tip at `end`."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    direction = (end - start) / np.linalg.norm(end - start)
    normal = np.array([-direction[1], direction[0]])
    neck = end - direction * head_length
    half_shaft, half_head = shaft_width / 2, head_width / 2
    return np.array([
        start + normal * half_shaft,
        neck + normal * half_shaft,
        neck + normal * half_head,
        end,
        neck - normal * half_head,
        neck - normal * half_shaft,
        start - normal * half_shaft,
    ])


def draw_arrow(ax, connection):
    """Draw one connection; a 'mixed' one as a red and a blue arrow abreast."""
    shaft = SHAFT_WIDTH[connection['strength']]
    start, end = np.asarray(connection['start']), np.asarray(connection['end'])

    if connection['sign'] == 'mixed':
        direction = (end - start) / np.linalg.norm(end - start)
        normal = np.array([-direction[1], direction[0]])
        half = shaft / 2
        # In y-down pixels, -normal is up the page for a rightward arrow
        parts = [('excitation', -normal * half / 2),
                 ('inhibition', normal * half / 2)]
        # Each half keeps the head of a full-width arrow, so the pair reads as
        # one arrow of that strength split by sign.
        for sign, offset in parts:
            ax.add_patch(Polygon(
                arrow_polygon(start + offset, end + offset, half,
                              shaft * HEAD_WIDTH_RATIO / 2,
                              shaft * HEAD_LENGTH_RATIO / 2),
                closed=True, color=SIGN_COLORS[sign], lw=0))
    else:
        ax.add_patch(Polygon(
            arrow_polygon(start, end, shaft, shaft * HEAD_WIDTH_RATIO,
                          shaft * HEAD_LENGTH_RATIO),
            closed=True, color=SIGN_COLORS[connection['sign']], lw=0))


def draw_neuron(ax, centre, size, color):
    """An upward triangle -- a pyramidal soma -- centred on `centre`."""
    x, y = centre
    half = size / 2
    height = size * np.sqrt(3) / 2
    vertices = [(x - half, y + height / 2), (x + half, y + height / 2),
                (x, y - height / 2)]
    ax.add_patch(Polygon(vertices, closed=True, facecolor=color,
                         edgecolor='black', lw=2, joinstyle='round'))


def plot_figure(save=True):
    with plt.rc_context({'svg.fonttype': 'none',
                         'font.family': 'DejaVu Sans'}):
        width, height = CANVAS_SIZE
        fig, ax = plt.subplots()
        fig.set_size_inches(width / 150, height / 150)
        ax.set_position([0, 0, 1, 1])
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)   # y down, as in the pixel frame
        ax.set_aspect('equal')
        ax.axis('off')

        for connection in CONNECTIONS:
            draw_arrow(ax, connection)

        for genotype, neurons in NEURONS.items():
            for centre in neurons['centres']:
                draw_neuron(ax, centre, neurons['size'], LAYER_COLORS[genotype])

        for node in NODES.values():
            ax.text(*node['xy'], node['text'], ha='center', va='center',
                    color=node.get('color', 'black'),
                    size=node.get('size', LABEL_SIZE), linespacing=1.3)

        for i, sign in enumerate(['excitation', 'inhibition']):
            ax.text(LEGEND_XY[0], LEGEND_XY[1] + i * LEGEND_SPACING,
                    sign.capitalize(), ha='center', va='center',
                    color=SIGN_COLORS[sign], size=LABEL_SIZE)

    if save:
        config.save_fig(fig, name='figure_6_summary_schematic',
                        subfolder='figure_6')

    return fig


def main():
    plot_figure()


if __name__ == '__main__':
    main()
