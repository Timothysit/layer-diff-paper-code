"""
Loading of pre-computed analysis intermediates.

Most per-cell metrics are stored as one csv per recording session, with one row
per ROI and columns identifying the session (``subject``, ``exp_date``,
``exp_num``, ``Plane``) and the ROI's depth below the cortical surface
(``depth_rel_surface``).  The helpers here concatenate those csvs and apply the
two selection steps common to every figure: an imaging-noise threshold, and a
depth window that selects somata of the layer of interest in each mouse line.
"""

import glob
import os

import numpy as np
import pandas as pd

from . import config


def load_csv_folder(folder, exclude_plane_files=True, drop_plane_zero=True):
    """
    Concatenate every csv in ``folder`` into one dataframe.

    Parameters
    ----------
    folder : str
        Folder holding one csv per recording session.
    exclude_plane_files : bool
        Skip files with 'plane' in the filename (per-plane intermediates that
        would otherwise duplicate rows).
    drop_plane_zero : bool
        Drop ROIs in imaging plane 0, which sits above the region of interest.
    """
    paths = sorted(glob.glob(os.path.join(folder, '*.csv')))
    if exclude_plane_files:
        paths = [x for x in paths if 'plane' not in os.path.basename(x)]
    if len(paths) == 0:
        raise FileNotFoundError(
            'No csv files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (folder, config.DATA_ROOT))

    df = pd.concat([pd.read_csv(x) for x in paths])
    if drop_plane_zero and 'Plane' in df.columns:
        df = df.loc[df['Plane'] > 0]

    return df.sort_values(['subject', 'exp_date', 'exp_num', 'Plane'])


def add_genotype(df, subject_col='subject'):
    """Add a ``mouseType`` column ('camkii' or 'rbp4') based on subject name."""
    df = df.copy()
    df['mouseType'] = [config.SUBJECT_TO_GENOTYPE[x] for x in df[subject_col]]
    return df


def apply_noise_threshold(df, noise_threshold=None, noise_col='Noise'):
    """Keep only ROIs whose imaging noise level is below the threshold."""
    if noise_threshold is None:
        return df
    return df.loc[df[noise_col] < noise_threshold]


def subset_somata_by_depth(df, depth_col='depth_rel_surface'):
    """
    Keep only ROIs lying in the soma depth window of their mouse line, i.e.
    L2/3 somata in camkii mice and L5 somata in rbp4 mice.
    """
    subsets = []
    for genotype, (depth_min, depth_max) in config.LAYER_DEPTH_RANGE.items():
        subsets.append(
            df.loc[
                (df['mouseType'] == genotype)
                & (df[depth_col] >= depth_min)
                & (df[depth_col] <= depth_max)
            ]
        )
    return pd.concat(subsets).reset_index(drop=True)


def load_noise_level_df(folder=None, roi_type='roi-pixel'):
    """Load the per-ROI imaging noise levels used to threshold cells."""
    folder = folder or config.data_path('single-roi-noise-level', 'use_coord')
    noise_df = pd.concat(
        [pd.read_csv(x) for x in sorted(glob.glob(os.path.join(folder, '*.csv')))]
    )
    noise_df = noise_df.loc[noise_df['roi_type'] == roi_type]
    return noise_df.sort_values(['subject', 'exp_date', 'exp_num', 'Plane'])


def group_by_session(df, metrics, index_cols=('subject', 'exp_date', 'exp_num')):
    """
    Average per-cell metrics within each recording session, so that each row of
    the returned dataframe is one session (one dot in the summary boxplots).
    """
    index_cols = list(index_cols)
    grouped = df.groupby(index_cols)[list(metrics)].mean().reset_index()
    return add_genotype(grouped)
