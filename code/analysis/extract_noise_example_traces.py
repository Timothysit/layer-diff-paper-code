"""
Build the intermediates behind Figure S7A-B and S7F-G: example cells.

Two things are shown cell by cell.  Panels A and B put a low-noise and a
high-noise cell of each layer side by side, with the noise metric that the study
thresholds on printed against each.  Panels F and G show what the central-four-
pixel readout actually is: one cell's Suite2p silhouette with the four pixels
marked inside it, and the two traces that come out.

Everything is read from two imaging planes on the lab server, a few hundred MB
apiece, plus their Suite2p output.  This script reduces them to the traces and
the small image crops the panels draw.

``noise_example_traces.npz``
    For each of the four cells of panels A and B: its dF/F trace, its time base
    and its noise level.  For each of the two cells of panels F and G: a 20x20
    pixel crop of its Suite2p mask, the same crop marking the central four
    pixels, and its full-ROI and 4-pixel traces.

Like the other scripts here it reads data that is not part of the published
dataset; its output is.

Note on the published panel B.  Its two traces are labelled L2/3 and L5, but
both come from TS020, an rbp4 mouse: the upper one is plane 10 cell 76 at
nu = 33.91%, not TS021 plane 3 cell 76, which is the L2/3 mouse's cell of the
same number and sits at nu = 37.83%.  Both are extracted here so the panel can
be drawn either way; see the note in ``code/plotting/figure_s7abfg.py``.

Inputs
------
<subjects>/<session>/<date>_<num>_<subject>_roi_pixel_plane_<n>.nc
    The 4-pixel readout of every ROI in one imaging plane, from which the noise
    levels of panels A and B are computed.
<subjects>/<session>/<date>_<num>_<subject>_roi_pixel_use_coord_plane_<n>.nc
    The same readout with the coordinate correction, for the traces of F and G.
<subjects>/<session>/<date>_<num>_<subject>_plane<n>.nc
    The full Suite2p ROI fluorescence of the same plane.
<subjects>/<session>/suite2p/combined/{stat,iscell}.npy
    The Suite2p ROI masks, for the silhouettes of F and G.

Usage
-----
    python code/analysis/extract_noise_example_traces.py --dry-run
    python code/analysis/extract_noise_example_traces.py
"""

import argparse
import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plotting import config  # noqa: E402


SERVER_MOUNTS = {
    'znas': '/run/user/1000/gvfs/smb-share:server=znas.local,share=subjects',
    'zinu': '/run/user/1000/gvfs/smb-share:server=zinu.local,share=subjects',
}

OUTPUT_FOLDER = 'noise-example-traces'
OUTPUT_TABLE = 'noise_example_traces.npz'

# Volume rate: 30 Hz over 12 planes.  The noise metric is divided by its square
# root so that recordings at different rates are comparable.
FRAME_RATE = 30 / 12

# The two planes everything on this figure comes from
PLANES = {
    'l23': dict(genotype='camkii', subject='TS021', exp_date='2022-08-24',
                exp_num='2', plane=3, server='znas'),
    'l5': dict(genotype='rbp4', subject='TS020', exp_date='2022-07-04',
               exp_num='3', plane=10, server='zinu'),
}

# The cells of panels A and B.  `published_b_l23` is the cell the published
# panel B actually draws in its L2/3 slot, which is from the L5 plane.
EXAMPLE_CELLS = {
    'a_l23': dict(plane='l23', cell=41),
    'a_l5': dict(plane='l5', cell=2),
    'b_l23': dict(plane='l23', cell=76),
    'b_l5': dict(plane='l5', cell=122),
    'published_b_l23': dict(plane='l5', cell=76),
}

# The cells of panels F and G, and the crop drawn around each
SILHOUETTE_CELLS = {'f': dict(plane='l23', cell=4), 'g': dict(plane='l5', cell=90)}
CROP_WIDTH = 20
FOUR_PIXEL_HALF_WIDTH = 2

# The imaging field of view, used to turn the crop into microns
FIELD_OF_VIEW_PIXELS = 512
OBJECTIVE_WIDTH_UM = 1000
ZOOM_LEVEL = 1.3
SCALE_BAR_PIXELS = 10


def session_folder(plane_info):
    return os.path.join(SERVER_MOUNTS[plane_info['server']],
                        plane_info['subject'], plane_info['exp_date'],
                        plane_info['exp_num'])


def open_plane(plane_info, kind):
    """One of the three per-plane datasets of a session."""
    folder = session_folder(plane_info)
    stem = '%s_%s_%s' % (plane_info['exp_date'], plane_info['exp_num'],
                         plane_info['subject'])
    names = {
        'roi_pixel': '%s_roi_pixel_plane_%d.nc' % (stem, plane_info['plane']),
        'roi_pixel_use_coord': '%s_roi_pixel_use_coord_plane_%d.nc'
                               % (stem, plane_info['plane']),
        'suite2p_roi': '%s_plane%d.nc' % (stem, plane_info['plane']),
    }
    path = os.path.join(folder, names[kind])
    if not os.path.exists(path):
        raise FileNotFoundError(
            'Missing %s\nThe imaging sessions are on the lab server; check that '
            'the share is mounted.' % path)
    return xr.open_dataset(path)


def d_f_over_f(raw):
    """dF/F against each cell's own mean fluorescence."""
    f0 = np.mean(raw, axis=1).reshape(-1, 1)
    return (raw - f0) / f0


def noise_level(traces):
    """
    The study's noise metric: the median absolute change between consecutive
    samples, scaled by the frame rate so recordings are comparable, in per cent.
    """
    return (np.nanmedian(np.abs(np.diff(traces, axis=-1)), axis=-1)
            / np.sqrt(FRAME_RATE)) * 100


def extract_noise_examples(out):
    """Panels A and B: one dF/F trace and noise level per example cell."""
    for plane_key, plane_info in PLANES.items():
        wanted = {name: spec['cell'] for name, spec in EXAMPLE_CELLS.items()
                  if spec['plane'] == plane_key}
        if not wanted:
            continue

        with open_plane(plane_info, 'roi_pixel') as ds:
            plane_ds = ds.isel(Plane=0)
            traces = d_f_over_f(plane_ds['rawSignal'].T.values)
            levels = noise_level(traces)
            time = plane_ds['Time'].values

        out['%s_time' % plane_key] = time
        for name, cell in wanted.items():
            out['%s_trace' % name] = traces[cell]
            out['%s_noise' % name] = levels[cell]
            out['%s_plane' % name] = plane_key
            print('  %-16s %s plane %d cell %3d: nu = %.2f%%'
                  % (name, plane_info['subject'], plane_info['plane'], cell,
                     levels[cell]))


def roi_mask_crops(plane_info, cell):
    """
    A crop of the cell's Suite2p silhouette, and the same crop marking the
    central four pixels the smaller readout averages.
    """
    suite2p_folder = os.path.join(session_folder(plane_info), 'suite2p', 'combined')
    stat = np.load(os.path.join(suite2p_folder, 'stat.npy'), allow_pickle=True)
    iscell = np.load(os.path.join(suite2p_folder, 'iscell.npy'))

    # Suite2p stores every plane in one combined array; keep this plane's ROIs
    # and, within them, the ones it classified as cells.
    plane_stat = np.array([s for s, c in zip(stat, iscell)
                           if s['iplane'] == plane_info['plane']])
    plane_iscell = np.array([c for s, c in zip(stat, iscell)
                             if s['iplane'] == plane_info['plane']])
    plane_stat = plane_stat[np.where(plane_iscell[:, 0] == 1)[0]]

    cell_stat = plane_stat[cell]
    # The combined array tiles the planes side by side; bring the coordinates
    # back into one field of view
    y_pix = np.asarray(cell_stat['ypix']) % FIELD_OF_VIEW_PIXELS
    x_pix = np.asarray(cell_stat['xpix']) % FIELD_OF_VIEW_PIXELS
    centre_y = cell_stat['med'][0] % FIELD_OF_VIEW_PIXELS
    centre_x = cell_stat['med'][1] % FIELD_OF_VIEW_PIXELS

    mask = np.full((FIELD_OF_VIEW_PIXELS, FIELD_OF_VIEW_PIXELS), np.nan)
    mask[y_pix, x_pix] = 1

    four_pixel = np.full_like(mask, np.nan)
    grid = np.meshgrid(
        np.arange(centre_y - FOUR_PIXEL_HALF_WIDTH,
                  centre_y + FOUR_PIXEL_HALF_WIDTH),
        np.arange(centre_x - FOUR_PIXEL_HALF_WIDTH,
                  centre_x + FOUR_PIXEL_HALF_WIDTH))
    four_pixel[grid[0], grid[1]] = 1

    y0 = int(centre_y - CROP_WIDTH / 2)
    x0 = int(centre_x - CROP_WIDTH / 2)
    crop = (slice(y0, y0 + CROP_WIDTH), slice(x0, x0 + CROP_WIDTH))
    return mask[crop], four_pixel[crop]


def extract_silhouettes(out):
    """Panels F and G: one cell's silhouette, four pixels, and both traces."""
    for panel, spec in SILHOUETTE_CELLS.items():
        plane_info = PLANES[spec['plane']]
        cell = spec['cell']

        mask_crop, four_pixel_crop = roi_mask_crops(plane_info, cell)
        out['%s_mask' % panel] = mask_crop
        out['%s_four_pixel' % panel] = four_pixel_crop

        with open_plane(plane_info, 'suite2p_roi') as ds:
            roi_ds = ds.isel(Plane=0).isel(Cell=cell)
            fluorescence = roi_ds['Fluorescence'].values
            out['%s_suite2p_trace' % panel] = (
                (fluorescence - np.mean(fluorescence)) / np.std(fluorescence))
            out['%s_time' % panel] = roi_ds['Time'].values

        with open_plane(plane_info, 'roi_pixel_use_coord') as ds:
            out['%s_four_pixel_trace' % panel] = (
                ds.isel(Cell=cell)['zScoredRawSignal'].values)

        out['%s_genotype' % panel] = plane_info['genotype']
        out['%s_exp_id' % panel] = '%s_%s_%s_plane_%d_cell_%d' % (
            plane_info['subject'], plane_info['exp_date'],
            plane_info['exp_num'], plane_info['plane'], cell)
        print('  panel %s: %s' % (panel.upper(), out['%s_exp_id' % panel]))

    # The crop is CROP_WIDTH pixels of a field of view this wide
    field_width_um = OBJECTIVE_WIDTH_UM / ZOOM_LEVEL
    out['scale_bar_pixels'] = SCALE_BAR_PIXELS
    out['scale_bar_um'] = SCALE_BAR_PIXELS / FIELD_OF_VIEW_PIXELS * field_width_um


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dest', default=config.data_path(OUTPUT_FOLDER),
                        help='where to write the output (default: %(default)s)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    if args.dry_run:
        print('  would write %s' % os.path.join(args.dest, OUTPUT_TABLE))
        return

    out = {}
    extract_noise_examples(out)
    extract_silhouettes(out)

    os.makedirs(args.dest, exist_ok=True)
    path = os.path.join(args.dest, OUTPUT_TABLE)
    np.savez_compressed(path, **out)
    print('  wrote %s (%.2f MB)' % (path, os.path.getsize(path) / 1e6))


if __name__ == '__main__':
    main()
