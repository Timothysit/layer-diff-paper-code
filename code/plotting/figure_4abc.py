"""
Figure 4A-C: visual responses in one example L2/3 and one example L5 session.

(A) An example L2/3 recording: black bars mark when a video was on screen, the
    pseudocolour raster shows population activity with cells ordered by their
    mean activity over the window, and videographic motion energy runs below.
(B) The same for an example L5 session.
(C) Mean response to video onset for four example cells, two from each session,
    taken at the 25th and 75th percentile of visual response.  The shaded span
    is the window over which the response is averaged.

Inputs
------
example-vis-raster/*_vis_raster.npz
    Written by ``code/analysis/extract_example_vis_raster.py`` from the raw
    recordings: the window of activity the rasters show, the video-onset trace
    and motion energy over that window, and each cell's trial-averaged response
    as a fraction of its own pre-stimulus baseline.

Usage
-----
    python -m plotting.figure_4abc
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as spimage
import sciplotlib.style as splstyle

from . import config


DATA_FOLDER = config.data_path('example-vis-raster')

# Display order: L2/3 on top as panel A, L5 below as panel B
EXAMPLES = [
    dict(panel='A', genotype='camkii', session='TS035_2023-06-10_5'),
    dict(panel='B', genotype='rbp4', session='TS034_2023-05-21_4'),
]

GAUSSIAN_SIGMAS = [2, 0.5]  # smoothing of the raster image, (cells, time)
VMIN, VMAX = -2, 2          # colour limits of the raster, in units of z-score
SCALEBAR_CELLS = 1000
SCALEBAR_SECONDS = 10

# Where the response window is shaded in panel C, in seconds from video onset
RESPONSE_WINDOW = (0, 3.5)

# The four example cells of panel C: which session, which percentile of visual
# response, and how the trace is drawn
EXAMPLE_CELLS = [
    dict(label='Cell 1', genotype='camkii', percentile=75, linestyle='-',
         label_y=0.21),
    dict(label='Cell 2', genotype='camkii', percentile=25, linestyle='--',
         label_y=0.14),
    dict(label='Cell 3', genotype='rbp4', percentile=75, linestyle='-',
         label_y=0.07),
    dict(label='Cell 4', genotype='rbp4', percentile=25, linestyle='--',
         label_y=0.00),
]



def load_examples():
    """Load both example sessions, in the order they are drawn."""
    paths = {os.path.basename(p): p
             for p in glob.glob(os.path.join(DATA_FOLDER, '*_vis_raster.npz'))}
    if not paths:
        raise FileNotFoundError(
            'No files in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or rebuild this folder with '
            'code/analysis/extract_example_vis_raster.py'
            % (DATA_FOLDER, config.DATA_ROOT))

    examples = []
    for example in EXAMPLES:
        name = '%s_%s_vis_raster.npz' % (example['genotype'], example['session'])
        if name not in paths:
            raise FileNotFoundError('%s not in %s' % (name, DATA_FOLDER))
        with np.load(paths[name]) as data:
            loaded = {key: data[key] for key in data.files}
        # The entry's own fields win, so that `genotype` stays a plain string
        # rather than the 0-d array the npz carries
        examples.append(dict(loaded, **example))
        print('Figure 4%s %s (%s): %d cells over %g-%g s'
              % (example['panel'], config.GENOTYPE_TO_LAYER[example['genotype']],
                 example['session'], loaded['raster_activity'].shape[0],
                 loaded['window'][0], loaded['window'][1]))
    return examples


def plot_panels_ab(examples, save=True):
    """Panels A and B: the two example rasters with their video bars."""
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        # Per session: a thin row of video bars, the raster, and motion energy
        fig, axs = plt.subplots(
            6, 1, sharex=True,
            gridspec_kw={'height_ratios': [0.25, 3, 0.5, 0.25, 3, 0.5]})
        fig.set_size_inches(9, 4)

        for n_example, example in enumerate(examples):
            onset_ax, raster_ax, motion_ax = axs[n_example * 3:n_example * 3 + 3]
            window = example['window']
            n_cells = example['raster_activity'].shape[0]

            # Bars are drawn only where a video was on, so the zeros are hidden
            onset = np.where(example['video_onset'] == 0, np.nan,
                             example['video_onset'])
            onset_ax.bar(example['video_onset_time'], onset, color='black',
                         lw=4, edgecolor='black')

            # Cells are ordered by their mean activity over the drawn window
            activity = example['raster_activity']
            sort_idx = np.argsort(np.mean(activity, axis=1))[::-1]
            raster = spimage.gaussian_filter(activity[sort_idx],
                                             sigma=GAUSSIAN_SIGMAS)
            image = raster_ax.imshow(
                raster, extent=[window[0], window[-1], 1, n_cells],
                cmap='bwr', vmin=VMIN, vmax=VMAX, aspect='auto',
                interpolation='none')
            if n_example == 0:
                colorbar_image = image

            motion_ax.plot(
                example['motion_energy_time'],
                example['motion_energy'] / example['motion_energy_baseline'],
                color='black', lw=1)

            # Cell-count scale bar, and the two example cells of panel C marked
            # at fixed heights up the raster
            raster_ax.plot([window[0], window[0]], [0, SCALEBAR_CELLS],
                           color='black', clip_on=False)
            # Reads upward from the foot of the bar, so it stays inside the
            # raster even where 1000 cells is a small part of the axis
            raster_ax.annotate(
                '%d cells' % SCALEBAR_CELLS,
                xy=(window[0], 0), xytext=(-6, 0), textcoords='offset points',
                rotation=90, rotation_mode='anchor', ha='left', va='bottom',
                size=11, annotation_clip=False)

            color = config.GENOTYPE_COLORS[example['genotype']]
            for cell in EXAMPLE_CELLS:
                if cell['genotype'] != example['genotype']:
                    continue
                height = n_cells * (0.75 if cell['percentile'] == 75 else 0.25)
                raster_ax.scatter(window[-1], height, marker='<', color=color,
                                  s=20, clip_on=False)
                raster_ax.text(window[-1] + 4, height, cell['label'], size=11,
                               color=color, ha='center', va='center')

        for ax in axs:
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.set_xticks([])
            ax.set_yticks([])

        # The two motion traces share a scale, so one scale bar covers both.
        # Motion energy is drawn as a multiple of its own pre-stimulus mean,
        # which is what the scale bar counts.
        axs[2].sharey(axs[5])
        first_window = examples[0]['window']
        axs[2].plot([first_window[0] - 0.5] * 2, [1, 3], color='black')
        axs[2].text(first_window[0] - 0.6, 2, '2x mean', size=11, ha='right',
                    va='center')
        axs[2].annotate('Motion energy', xy=(0, 1), xycoords='axes fraction',
                        xytext=(4, 2), textcoords='offset points', size=11)

        last_window = examples[-1]['window']
        axs[4].plot([last_window[0], last_window[0] + SCALEBAR_SECONDS], [0, 0],
                    color='black', clip_on=False)
        axs[4].annotate('%d s' % SCALEBAR_SECONDS,
                        xy=(last_window[0] + SCALEBAR_SECONDS / 2, 0),
                        xytext=(0, -6), textcoords='offset points',
                        ha='center', va='top', size=11, annotation_clip=False)
        axs[0].annotate('Video', xy=(0, 0.5), xycoords='axes fraction',
                        xytext=(-6, 0), textcoords='offset points',
                        ha='right', va='center', size=11,
                        annotation_clip=False)

        cbar_ax = fig.add_axes([0.96, 0.2, 0.02, 0.5])
        cbar = fig.colorbar(colorbar_image, cbar_ax)
        cbar.outline.set_visible(False)
        cbar_ax.tick_params(length=0)
        cbar.set_label('Activity (z-scored)', size=11)

    if save:
        config.save_fig(fig, name='figure_4ab_example_vis_raster',
                        subfolder='figure_4')

    return fig


def plot_panel_c(examples, save=True):
    """Panel C: onset-aligned responses of four example cells."""
    by_genotype = {example['genotype']: example for example in examples}

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(4, 4)

        for cell in EXAMPLE_CELLS:
            example = by_genotype[cell['genotype']]
            component = example['vid_component']
            color = config.GENOTYPE_COLORS[cell['genotype']]

            # The cell whose total response is nearest that percentile
            total = np.sum(component, axis=1)
            target = np.percentile(total, cell['percentile'])
            cell_idx = int(np.argmin(np.abs(total - target)))

            ax.plot(example['psth_time'], component[cell_idx, :], color=color,
                    linestyle=cell['linestyle'])
            ax.text(3, cell['label_y'], cell['label'], color=color, size=11)

            print('%s: %s cell %d, %dth percentile of visual response'
                  % (cell['label'], config.GENOTYPE_TO_LAYER[cell['genotype']],
                     cell_idx, cell['percentile']))

        # The window the response is averaged over in panels D to F
        ax.axvspan(*RESPONSE_WINDOW, color='gray', alpha=0.15, lw=0)
        ax.set_ylabel('Visual response\n(relative to baseline)', size=11)
        ax.set_xlabel('Time from video onset (s)', size=11)

    if save:
        config.save_fig(fig, name='figure_4c_example_cell_onset_traces',
                        subfolder='figure_4')

    return fig


def main():
    examples = load_examples()
    plot_panels_ab(examples)
    plot_panel_c(examples)


if __name__ == '__main__':
    main()
