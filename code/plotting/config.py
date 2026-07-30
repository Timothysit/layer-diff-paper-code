"""
Shared configuration for all figure-plotting scripts.

Paths point at the pre-computed analysis intermediates (csv / npy / pkl files)
produced by the scripts in ``code/analysis`` and published on figshare.  They
are expected in ``<repo>/data``; override that with the ``LAYER_DIFF_DATA``
environment variable, e.g.

    export LAYER_DIFF_DATA=/path/to/downloaded/data

Figures are written to ``LAYER_DIFF_FIGS`` (default: ``<repo>/figures``).
"""

import os

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_ROOT = os.environ.get('LAYER_DIFF_DATA', os.path.join(REPO_ROOT, 'data'))
FIG_ROOT = os.environ.get('LAYER_DIFF_FIGS', os.path.join(REPO_ROOT, 'figures'))

FIG_EXTS = ['.png', '.svg']


def data_path(*parts):
    """Join path components onto the analysis-intermediates root."""
    return os.path.join(DATA_ROOT, *parts)


def fig_path(*parts):
    """Join path components onto the figure-output root, creating directories."""
    path = os.path.join(FIG_ROOT, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def save_fig(fig, name, subfolder='', exts=None, dpi=300):
    """Save a figure to FIG_ROOT/<subfolder>/<name><ext> for each extension."""
    exts = FIG_EXTS if exts is None else exts
    out_dir = os.path.join(FIG_ROOT, subfolder)
    os.makedirs(out_dir, exist_ok=True)
    for ext in exts:
        out_path = os.path.join(out_dir, name + ext)
        print('Saving figure to %s' % out_path)
        fig.savefig(out_path, dpi=dpi, bbox_inches='tight', transparent=True)


# --------------------------------------------------------------------------- #
# Mouse lines and layers
# --------------------------------------------------------------------------- #
# Two mouse lines are used as a proxy for cortical layer:
#   camkii : TetO-GCaMP6s;CaMKIIa-tTA  -> all excitatory cells, L2/3 recordings
#   rbp4   : Rbp4-Cre;Ai94 (TITL-GCaMP6s) -> L5 excitatory cells

GENOTYPE_TO_LAYER = {
    'camkii': 'Layer 2/3',
    'rbp4': 'Layer 5',
}

GENOTYPE_COLORS = {
    'camkii': '#4CA1A3',   # green, L2/3
    'rbp4': '#511281',     # purple, L5
}

# Depth (um, relative to cortical surface) used to select somata of each layer
LAYER_DEPTH_RANGE = {
    'camkii': [210, 270],  # L2/3 somata
    'rbp4': [420, 480],    # L5 somata
}

MOUSE_TYPE_NAMES = {
    'rbp4': ['TS020', 'TS022', 'TS023', 'TS034', 'TS037', 'TS040'],
    'camkii': ['TS026', 'TS027', 'TS021', 'TS032', 'TS035'],
}

SUBJECT_TO_GENOTYPE = {
    subject: genotype
    for genotype, subjects in MOUSE_TYPE_NAMES.items()
    for subject in subjects
}

# Ordering used on every layer-comparison axis: L5 first, then L2/3
GENOTYPE_ORDER = ['rbp4', 'camkii']

# Threshold on the Suite2p-derived noise level used to exclude poorly-imaged ROIs
NOISE_THRESHOLD = 25
