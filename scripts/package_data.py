"""
Package the staged dataset into the archive that gets deposited.

``stage_data.py`` assembles the data folder; this script turns that folder into
something uploadable: a description of what each part holds and which panels
read it, a checksum file so a download can be verified, and one compressed
archive.

The description and checksums are written **into** the data folder, so they are
part of the archive and survive the download.

Usage
-----
    # what the archive would contain, and how big it is
    python scripts/package_data.py --dry-run

    # write DATASET.md and SHA256SUMS, then build the archive
    python scripts/package_data.py

    # skip the archive and just refresh the two generated files
    python scripts/package_data.py --no-archive

The archive is written next to the data folder by default, since it is usually
larger than anything that belongs in the repository.
"""

import argparse
import hashlib
import os
import sys
import tarfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage_data import DEFAULT_DEST, human, load_manifest  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ARCHIVE_STEM = 'layer-diff-paper-data'

# Files this script generates, which are therefore not themselves checksummed
GENERATED = ['DATASET.md', 'SHA256SUMS']

CITATION = (
    'Sit, T. P. H., Bimbard, C., Lebedeva, A., Carandini, M., Coen, P. & '
    'Harris, K. D. Different representations in layer 2/3 and layer 5 '
    'excitatory neurons of the primary visual cortex.')

DESCRIPTION_HEADER = """\
# Different representations in layer 2/3 and layer 5 excitatory neurons of the primary visual cortex

Analysis intermediates for the figures of:

> %s

These are pre-computed summaries -- correlations, population coupling indices,
SVCA and cvPCA outputs, and a few reduced example recordings -- not raw imaging
or electrophysiology.  Everything here is what the figure code reads; nothing
here needs the raw recordings to use.

**%d files in %d folders, %s unpacked.**

## How to use it

Unpack this archive and point the figure code at it:

    git clone https://github.com/Timothysit/layer-diff-paper-code
    cd layer-diff-paper-code
    export LAYER_DIFF_DATA=/path/to/%s
    uv sync
    cd code && uv run --project .. python -m plotting.figure_1cd

To check the download is complete:

    python scripts/stage_data.py --check --dest $LAYER_DIFF_DATA

and to verify it is intact:

    cd $LAYER_DIFF_DATA && sha256sum -c SHA256SUMS

## Layout

One folder per group of intermediates, laid out the way the figure code expects.
`%s` in the repository is the machine-readable version of what follows, and
records which panels read each folder.

"""


def walk_files(root):
    """Every file under ``root``, as paths relative to it, sorted."""
    found = []
    for folder, _, names in os.walk(root):
        for name in names:
            path = os.path.join(folder, name)
            found.append(os.path.relpath(path, root))
    return sorted(found)


def folder_stats(root, path):
    """Number of files and total bytes under one manifest entry's folder."""
    folder = os.path.join(root, path)
    if not os.path.isdir(folder):
        return 0, 0
    sizes = [os.path.getsize(os.path.join(folder, f))
             for f in os.listdir(folder)
             if os.path.isfile(os.path.join(folder, f))]
    return len(sizes), sum(sizes)


def write_description(root, datasets):
    """A DATASET.md describing every folder and the panels that read it."""
    # Several entries can share a folder, carrying different arrays out of the
    # same files; they are one row here, with their panels merged
    by_path = {}
    for dataset in datasets:
        entry = by_path.setdefault(dataset['path'], dict(figures=[], notes=[]))
        entry['figures'].extend(dataset['figures'])
        note = dataset.get('description', '').strip()
        if note and note not in entry['notes']:
            entry['notes'].append(note)

    lines = []
    total_files = total_bytes = 0
    for path in sorted(by_path):
        entry = by_path[path]
        count, size = folder_stats(root, path)
        total_files += count
        total_bytes += size

        panels = sorted(set(entry['figures']),
                        key=lambda p: (p.startswith('S'), p))
        lines.append('### `%s/`\n' % path)
        lines.append('%d files, %s.  Read by: %s.\n'
                     % (count, human(size),
                        ', '.join(panels) if panels else 'no panel'))
        for note in entry['notes']:
            lines.append(note + '\n')

    header = DESCRIPTION_HEADER % (CITATION, total_files, len(by_path),
                                   human(total_bytes), ARCHIVE_STEM,
                                   'data_manifest.toml')
    text = header + '\n'.join(lines)
    with open(os.path.join(root, 'DATASET.md'), 'w') as f:
        f.write(text)
    return total_files, total_bytes


def write_checksums(root):
    """A sha256sum-compatible file covering everything but the generated files."""
    paths = [p for p in walk_files(root) if p not in GENERATED]
    with open(os.path.join(root, 'SHA256SUMS'), 'w') as f:
        for rel in paths:
            digest = hashlib.sha256()
            with open(os.path.join(root, rel), 'rb') as data:
                for block in iter(lambda: data.read(1 << 20), b''):
                    digest.update(block)
            f.write('%s  %s\n' % (digest.hexdigest(), rel))
    return len(paths)


def build_archive(root, out_path):
    """
    One gzipped tar, rooted at a named folder rather than at the files.

    Unpacking it anywhere gives a single folder to point LAYER_DIFF_DATA at,
    instead of scattering two dozen folders into the current directory.
    """
    with tarfile.open(out_path, 'w:gz') as tar:
        tar.add(root, arcname=ARCHIVE_STEM)
    return os.path.getsize(out_path)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', default=DEFAULT_DEST,
                        help='staged data folder (default: %(default)s)')
    parser.add_argument('--out', default=None,
                        help='where to write the archive '
                             '(default: alongside the data folder)')
    parser.add_argument('--no-archive', action='store_true',
                        help='write DATASET.md and SHA256SUMS only')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    root = os.path.abspath(args.data)
    if not os.path.isdir(root):
        sys.exit('No data folder at %s.  Run scripts/stage_data.py first.' % root)

    datasets = load_manifest()
    out_path = args.out or os.path.join(os.path.dirname(root),
                                        ARCHIVE_STEM + '.tar.gz')

    if args.dry_run:
        files = walk_files(root)
        size = sum(os.path.getsize(os.path.join(root, f)) for f in files)
        print('%s\n  %d files, %s' % (root, len(files), human(size)))
        print('  would write DATASET.md and SHA256SUMS into it')
        print('  would write %s' % out_path)
        return

    count, size = write_description(root, datasets)
    print('DATASET.md: %d files in %s' % (count, human(size)))
    print('SHA256SUMS: %d files' % write_checksums(root))

    if args.no_archive:
        return

    start = time.time()
    archive_size = build_archive(root, out_path)
    print('%s: %s (%.0fs)'
          % (out_path, human(archive_size), time.time() - start))


if __name__ == '__main__':
    main()
