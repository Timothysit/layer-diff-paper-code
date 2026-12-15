# Different representations in layer 2/3 and layer 5 excitatory neurons of the primary visual cortex

Code to reproduce the figures in:

> Sit et al. *Different representations in layer 2/3 and layer 5 excitatory
> neurons of the primary visual cortex.*
> bioRxiv 2025.06.30.662366

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21788346.svg)](https://doi.org/10.5281/zenodo.21788346)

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
scripts/
  stage_data.py      assembles the published dataset from the analysis output
  package_data.py    describes, checksums and archives it for deposit
data/                analysis intermediates (downloaded, git-ignored)
figures/             generated output (git-ignored)
figures_static/      figures drawn by hand rather than generated (Figure 6)
data_manifest.toml   what the dataset holds and which panels read each part
```

Each `figure_*.py` script is self-contained: it loads the pre-computed analysis
intermediates it needs, runs the statistics reported in the paper, and writes the
panel to `figures/`.

## Installation

The environment is managed with [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # if you don't have uv already
uv sync
```

`uv sync` builds `.venv` from the pinned versions in `uv.lock`.

Some panels (Figure 2F and others) fit linear mixed effects models with `lme4`
through `pymer4`, and are skipped unless you add that group:

```bash
uv sync --group lme
```

`pymer4` reaches R through `rpy2`, which is compiled at install time. On Debian
or Ubuntu that needs R itself plus the headers and libraries it links against:

```bash
sudo apt install r-base-dev libbz2-dev
R -e 'install.packages("lme4")'
```

`rpy2` is pinned below 3.6, which is the last line that works with R 4.3; if you
are on R 4.4 or newer you can relax that pin in `pyproject.toml`. Scripts that
use a mixed effects model fall back to `statsmodels` when `pymer4` is missing,
and say so — but the fallback does not reproduce the p-values in the paper.

If Anaconda is ahead of `/usr` on your `PATH`, its `libstdc++` shadows the
system one and importing `pymer4` fails with `GLIBCXX_3.4.30 not found` while
loading `libR.so`. Preloading the system library gets around it:

```bash
LD_PRELOAD=/lib/x86_64-linux-gnu/libstdc++.so.6 uv run python -m plotting.figure_2ef
```

One script in `code/analysis` orders neurons with Rastermap, which nothing else
needs and which is not required to redraw any panel:

```bash
uv sync --group raster
```

## Data

The plotting scripts read pre-computed intermediates (per-ROI correlation
tables, SVCA / cvPCA outputs, and so on) rather than raw recordings. They are
archived on Zenodo at
[10.5281/zenodo.21788346](https://doi.org/10.5281/zenodo.21788346) as a single
301 MiB download, 794 MiB unpacked:

```bash
curl -LO https://zenodo.org/records/21788346/files/layer-diff-paper-data.tar.gz
tar xzf layer-diff-paper-data.tar.gz
```

That gives a single `layer-diff-paper-data/` folder. Either move its contents
into `data/` at the root of this repository, or leave it where it is and point
`LAYER_DIFF_DATA` at it:

```bash
export LAYER_DIFF_DATA=/path/to/layer-diff-paper-data
export LAYER_DIFF_FIGS=/path/to/figure/output   # optional, defaults to ./figures
```

`data_manifest.toml` describes every folder in the archive and lists the figure
panels that read it; `DATASET.md` inside the archive is the same thing written
out. To check a download is complete, and that it is intact:

```bash
uv run python scripts/stage_data.py --check
cd $LAYER_DIFF_DATA && sha256sum -c SHA256SUMS
```

## Usage

Run a panel script as a module from the `code/` directory:

```bash
cd code
uv run python -m plotting.figure_1cd
```

Each script prints the test statistics reported in the corresponding figure
legend, and saves `.png` and `.svg` versions of the panel.

Figure 6, the summary schematic, was drawn by hand in Inkscape and reads no data.
It is kept as published in `figures_static/figure_6_summary.svg`.
`code/plotting/figure_6.py` redraws it in matplotlib, with the inputs, layers and
arrows listed as data, so the diagram can be extended. It is close to the
published figure but not identical to it.

## Recordings

Two mouse lines are used as a proxy for cortical layer:

| Line | Genotype | Layer | Colour |
| --- | --- | --- | --- |
| `camkii` | TetO-GCaMP6s;CaMKIIa-tTA | Layer 2/3 | `#4CA1A3` |
| `rbp4` | Rbp4-Cre;Ai94 (TITL-GCaMP6s) | Layer 5 | `#511281` |

Somata are selected by depth below the cortical surface: 210–270 µm for L2/3 in
`camkii` mice, 420–480 µm for L5 in `rbp4` mice.
