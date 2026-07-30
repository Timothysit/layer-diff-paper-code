# Layer differences in movement and visual responses in visual cortex

Code to reproduce the figures in:

> Sit et al. *Distinct population codes for movement and vision in superficial and
> deep layers of mouse visual cortex.*
> bioRxiv 2025.06.30.662366

## Repository layout

```
code/
  plotting/          one script per figure panel (or small group of panels)
    config.py        paths, mouse lines, colours, layer depth windows
    data_loading.py  loading and selection of pre-computed analysis outputs
    plot_utils.py    boxplot, significance brackets, per-session dots
    figure_1cd.py    Figure 1C, 1D
    ...
  analysis/          scripts that turn raw recordings into the intermediates
                     consumed by code/plotting
figures/             generated output (git-ignored)
```

Each `figure_*.py` script is self-contained: it loads the pre-computed analysis
intermediates it needs, runs the statistics reported in the paper, and writes the
panel to `figures/`.

## Data

The plotting scripts read pre-computed intermediates (per-ROI correlation tables,
SVCA / cvPCA outputs, and so on) rather than raw recordings. Point the scripts at
your copy of these files with:

```bash
export LAYER_DIFF_DATA=/path/to/analysis-intermediates
export LAYER_DIFF_FIGS=/path/to/figure/output   # optional, defaults to ./figures
```

## Usage

Run a panel script as a module from the `code/` directory:

```bash
cd code
python -m plotting.figure_1cd
```

Each script prints the test statistics reported in the corresponding figure
legend, and saves `.png` and `.svg` versions of the panel.

## Installation

```bash
pip install -r requirements.txt
```

## Recordings

Two mouse lines are used as a proxy for cortical layer:

| Line | Genotype | Layer | Colour |
| --- | --- | --- | --- |
| `camkii` | TetO-GCaMP6s;CaMKIIa-tTA | Layer 2/3 | `#4CA1A3` |
| `rbp4` | Rbp4-Cre;Ai94 (TITL-GCaMP6s) | Layer 5 | `#511281` |

Somata are selected by depth below the cortical surface: 210–270 µm for L2/3 in
`camkii` mice, 420–480 µm for L5 in `rbp4` mice.
