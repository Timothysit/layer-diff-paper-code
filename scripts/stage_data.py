"""
Assemble the published dataset from the full analysis output tree.

The analysis code writes far more intermediates than the figures need.  This
script reads ``data_manifest.toml`` and copies only the files listed there into
a self-contained data folder, preserving the relative layout that the plotting
scripts expect.  That folder is what gets uploaded to figshare.

Two things keep the published dataset small.  A manifest entry names one folder
and does not descend into it, so the ``archive/`` and ``backup/`` subfolders of
superseded runs are left behind.  And an entry may list ``npz_keys``, in which
case each ``.npz`` is repacked with only those arrays -- the SVCA and cvPCA
outputs are dominated by projections and weight matrices that no panel draws.

Usage
-----
    # what would be copied, and how big it is
    python scripts/stage_data.py --dry-run

    # copy (skips files already present and unchanged)
    python scripts/stage_data.py

    # only the folders needed by one figure
    python scripts/stage_data.py --figures 1C 1D

    # verify an existing data folder (e.g. after unzipping the figshare download)
    python scripts/stage_data.py --check --dest ./data

Defaults for --source and --dest can be set with the LAYER_DIFF_SOURCE and
LAYER_DIFF_DATA environment variables.
"""

import argparse
import fnmatch
import os
import shutil
import sys
import tomllib
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(REPO_ROOT, 'data_manifest.toml')

DEFAULT_SOURCE = os.environ.get('LAYER_DIFF_SOURCE', '/home/timothysit/filmworld-analysis')
DEFAULT_DEST = os.environ.get('LAYER_DIFF_DATA', os.path.join(REPO_ROOT, 'data'))


def human(n_bytes):
    """Format a byte count the way du -h does."""
    for unit in ['B', 'K', 'M', 'G', 'T']:
        if n_bytes < 1024 or unit == 'T':
            return '%.1f%s' % (n_bytes, unit)
        n_bytes /= 1024


def load_manifest(path=MANIFEST):
    with open(path, 'rb') as f:
        datasets = tomllib.load(f)['dataset']
    for d in datasets:
        d.setdefault('include', ['*'])
        d.setdefault('exclude', [])
        d.setdefault('recursive', False)
        d.setdefault('figures', [])
        d.setdefault('npz_keys', [])
        d.setdefault('keep_whole', [])
        d.setdefault('generated_by', None)
    return datasets


def select_datasets(datasets, keys=None, figures=None):
    """Filter the manifest by dataset key and/or figure panel."""
    if keys:
        datasets = [d for d in datasets if d['key'] in keys]
        missing = set(keys) - {d['key'] for d in datasets}
        if missing:
            sys.exit('Unknown dataset key(s): %s' % ', '.join(sorted(missing)))
    if figures:
        wanted = {f.upper() for f in figures}
        datasets = [d for d in datasets
                    if wanted & {f.upper() for f in d['figures']}]
    return datasets


def matching_files(root, dataset):
    """
    Relative paths of the files in ``root`` selected by a manifest entry.

    Returns them sorted, so that the report and the copy order are stable.
    """
    folder = os.path.join(root, dataset['path'])
    if not os.path.isdir(folder):
        return None

    rel_paths = []
    for dir_path, dir_names, file_names in os.walk(folder):
        if not dataset['recursive']:
            dir_names[:] = []
        for name in file_names:
            if not any(fnmatch.fnmatch(name, p) for p in dataset['include']):
                continue
            if any(fnmatch.fnmatch(name, p) for p in dataset['exclude']):
                continue
            rel_paths.append(
                os.path.relpath(os.path.join(dir_path, name), folder))
    return sorted(rel_paths)


def repacks(dataset, rel_path):
    """Whether this file gets stripped down to ``npz_keys`` on the way out."""
    name = os.path.basename(rel_path)
    return (dataset['npz_keys']
            and name.endswith('.npz')
            and not any(fnmatch.fnmatch(name, p) for p in dataset['keep_whole']))


def staged_size(path, dataset, rel_path):
    """
    Size this file will occupy in the published dataset.

    A repacked npz is a zip archive with one member per array, so the published
    size is the compressed size of just the members that survive.
    """
    if not repacks(dataset, rel_path):
        return os.path.getsize(path)
    wanted = {k + '.npy' for k in dataset['npz_keys']}
    with zipfile.ZipFile(path) as z:
        return sum(i.compress_size for i in z.infolist() if i.filename in wanted)


def repack_npz(src, dst, keys):
    """Write a copy of an npz holding only ``keys``."""
    import numpy as np  # only needed when a manifest entry asks for repacking

    with np.load(src, allow_pickle=True) as d:
        missing = [k for k in keys if k not in d.files]
        if missing:
            sys.exit('%s has no array(s) %s' % (src, ', '.join(missing)))
        np.savez_compressed(dst, **{k: d[k] for k in keys})


def report(datasets, source, dest):
    """Print one line per dataset and return [(dataset, rel_paths, n_bytes)]."""
    rows = []
    for dataset in datasets:
        # Folders written straight into the data root by a script in
        # code/analysis are already in their published form; there is nothing
        # to copy, so they are measured where they already are.
        root = dest if dataset['generated_by'] else source
        rel_paths = matching_files(root, dataset)
        if rel_paths is None:
            print('  MISSING  %-22s %s' % (dataset['key'], dataset['path']))
            continue
        folder = os.path.join(root, dataset['path'])
        raw_bytes = sum(os.path.getsize(os.path.join(folder, p)) for p in rel_paths)
        n_bytes = sum(staged_size(os.path.join(folder, p), dataset, p)
                      for p in rel_paths)
        rows.append((dataset, rel_paths, n_bytes))
        note = ', '.join(dataset['figures'])
        if dataset['generated_by']:
            note = 'written by %s   %s' % (dataset['generated_by'], note)
        elif n_bytes < raw_bytes:
            note = 'repacked from %s   %s' % (human(raw_bytes), note)
        print('  %-22s %6d files %8s  %s'
              % (dataset['key'], len(rel_paths), human(n_bytes), note))
    print('  %-22s %6d files %8s  TOTAL'
          % ('', sum(len(r[1]) for r in rows), human(sum(r[2] for r in rows))))
    return rows


def up_to_date(src, dst, dataset, rel_path):
    """
    Whether an already-staged file can be left alone.

    A plain copy matches if it is the same size; a repacked npz matches if it
    holds exactly the arrays the manifest currently asks for, so that editing
    ``npz_keys`` rebuilds the affected files.
    """
    if not repacks(dataset, rel_path):
        return os.path.getsize(dst) == os.path.getsize(src)
    try:
        with zipfile.ZipFile(dst) as z:
            return set(z.namelist()) == {k + '.npy' for k in dataset['npz_keys']}
    except zipfile.BadZipFile:
        return False


def copy_dataset(dataset, rel_paths, source, dest):
    """Copy a dataset's files, skipping any already present at the right size."""
    src_folder = os.path.join(source, dataset['path'])
    dst_folder = os.path.join(dest, dataset['path'])
    n_copied = 0
    for rel_path in rel_paths:
        src = os.path.join(src_folder, rel_path)
        dst = os.path.join(dst_folder, rel_path)
        if os.path.exists(dst) and up_to_date(src, dst, dataset, rel_path):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if repacks(dataset, rel_path):
            repack_npz(src, dst, dataset['npz_keys'])
        else:
            shutil.copy2(src, dst)
        n_copied += 1
    return n_copied


def check(datasets, source, dest):
    """Report files that the manifest expects but that are absent from ``dest``."""
    n_missing = 0
    for dataset in datasets:
        if dataset['generated_by']:
            present = matching_files(dest, dataset) or []
            status = 'ok' if present else 'MISSING, run %s' % dataset['generated_by']
            n_missing += 0 if present else 1
            print('  %-22s %6d files       %s'
                  % (dataset['key'], len(present), status))
            continue
        expected = matching_files(source, dataset)
        if expected is None:
            print('  cannot check %s: not in source tree' % dataset['key'])
            continue
        present = matching_files(dest, dataset) or []
        missing = sorted(set(expected) - set(present))
        n_missing += len(missing)
        status = 'ok' if not missing else '%d MISSING' % len(missing)
        print('  %-22s %6d/%d files  %s'
              % (dataset['key'], len(present), len(expected), status))
        for name in missing[:5]:
            print('      %s' % name)
        if len(missing) > 5:
            print('      ... and %d more' % (len(missing) - 5))
    return n_missing


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', default=DEFAULT_SOURCE,
                        help='full analysis output tree (default: %(default)s)')
    parser.add_argument('--dest', default=DEFAULT_DEST,
                        help='data folder to build (default: %(default)s)')
    parser.add_argument('--datasets', nargs='+', metavar='KEY',
                        help='only these manifest keys')
    parser.add_argument('--figures', nargs='+', metavar='PANEL',
                        help='only the folders needed by these panels, e.g. 1C 1D')
    parser.add_argument('--dry-run', action='store_true',
                        help='report what would be copied, then stop')
    parser.add_argument('--check', action='store_true',
                        help='verify --dest holds every file the manifest lists')
    args = parser.parse_args()

    datasets = select_datasets(load_manifest(), args.datasets, args.figures)
    if not datasets:
        sys.exit('No datasets selected.')

    if args.check:
        print('Checking %s against %s' % (args.dest, args.source))
        n_missing = check(datasets, args.source, args.dest)
        print('\n%s' % ('All files present.' if not n_missing
                        else '%d file(s) missing.' % n_missing))
        return 1 if n_missing else 0

    print('Source: %s\nDest:   %s\n' % (args.source, args.dest))
    rows = report(datasets, args.source, args.dest)

    if args.dry_run:
        return 0

    print('\nCopying...')
    for dataset, rel_paths, _ in rows:
        if dataset['generated_by']:
            print('  %-22s already in place, written by %s'
                  % (dataset['key'], dataset['generated_by']))
            continue
        n_copied = copy_dataset(dataset, rel_paths, args.source, args.dest)
        print('  %-22s %d new, %d already present'
              % (dataset['key'], n_copied, len(rel_paths) - n_copied))
    return 0


if __name__ == '__main__':
    sys.exit(main())
