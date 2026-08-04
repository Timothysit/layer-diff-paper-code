"""
Deposit the packaged dataset on figshare.

Creates a private article, reserves a DOI for it so the manuscript can cite the
dataset before it is public, and uploads the archive that ``package_data.py``
built.  Nothing is made public: figshare articles stay private until they are
explicitly published, and publishing is deliberately left to the web interface
because it cannot be undone.

Re-running with ``--article`` uploads into an existing article instead of
creating another one, which is how a corrected archive replaces an earlier one.

Authentication
--------------
Needs a figshare personal token with upload and edit scope, from
<https://figshare.com/account/applications>.  Put it in a file that only you can
read and pass it with ``--token-file``:

    printf '%s' 'YOUR_TOKEN' > ~/.config/figshare/token
    chmod 600 ~/.config/figshare/token

The token is never printed, and is not accepted on the command line, so it stays
out of shell history.

Usage
-----
    # what would happen, without touching figshare
    python scripts/deposit_figshare.py --dry-run

    # create the article, reserve a DOI, upload
    python scripts/deposit_figshare.py

    # replace the file on an article that already exists
    python scripts/deposit_figshare.py --article 12345678
"""

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage_data import human  # noqa: E402

API = 'https://api.figshare.com/v2'

DEFAULT_TOKEN_FILE = os.path.expanduser('~/.config/figshare/token')
DEFAULT_ARCHIVE = os.path.expanduser(
    '~/Dropbox/layerDiffPaper/layer-diff-paper-data.tar.gz')

TITLE = ('Analysis intermediates for "Different representations in layer 2/3 '
         'and layer 5 excitatory neurons of the primary visual cortex"')

# figshare license 1 is CC BY 4.0, the usual choice for a dataset
LICENSE = 1
DEFINED_TYPE = 'dataset'

# Figshare will not publish an article with no category, so they are set here
# rather than left to the web interface.  Ids come from /v2/categories.
CATEGORIES = [
    24745,   # Sensory systems
    24826,   # Vision science
    30331,   # Behavioural neuroscience
]

KEYWORDS = ['visual cortex', 'cortical layers', 'two-photon calcium imaging',
            'Neuropixels', 'spontaneous activity', 'movement',
            'population coding', 'mouse']

DESCRIPTION = """\
Pre-computed analysis intermediates for every figure of Sit et al.,
"Different representations in layer 2/3 and layer 5 excitatory neurons of the
primary visual cortex".

These are summaries -- per-ROI correlations with movement, population coupling
indices, shared variance component (SVCA) and cross-validated PCA spectra,
regression and decoding results, and a few reduced example recordings -- rather
than raw two-photon or Neuropixels data. Together with the code they are enough
to redraw every published panel and recompute every statistic quoted in the
figure legends.

The archive unpacks to a single folder of 2501 files in 43 subfolders (794 MB
unpacked). DATASET.md inside it describes each subfolder and lists the figure
panels that read it, and SHA256SUMS allows the download to be verified.

Code: https://github.com/Timothysit/layer-diff-paper-code
"""

def read_token(path):
    if not os.path.isfile(path):
        sys.exit('No token file at %s.  See the docstring of this script for '
                 'how to create one.' % path)
    mode = os.stat(path).st_mode & 0o077
    if mode:
        print('warning: %s is readable by others; chmod 600 it' % path)
    with open(path) as f:
        token = f.read().strip()
    if not token:
        sys.exit('Token file %s is empty.' % path)
    return token


def request(token, method, url, body=None, raw=None, expect=(200, 201, 202, 204)):
    """One authenticated call, returning parsed JSON or None."""
    data = raw if raw is not None else (
        json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header('Authorization', 'token %s' % token)
    if raw is None and body is not None:
        req.add_header('Content-Type', 'application/json')

    try:
        with urllib.request.urlopen(req) as response:
            if response.status not in expect:
                sys.exit('%s %s returned %d' % (method, url, response.status))
            payload = response.read()
    except urllib.error.HTTPError as error:
        # figshare puts a useful message in the body; the token is not in it
        sys.exit('%s %s failed: %d %s\n%s'
                 % (method, url, error.code, error.reason,
                    error.read().decode('utf-8', 'replace')[:500]))
    return json.loads(payload) if payload else None


def create_article(token):
    """A new private article, returning its numeric id."""
    result = request(token, 'POST', '%s/account/articles' % API, body=dict(
        title=TITLE,
        description=DESCRIPTION,
        keywords=KEYWORDS,
        defined_type=DEFINED_TYPE,
        license=LICENSE,
        categories=CATEGORIES,
    ))
    return int(result['location'].rstrip('/').rsplit('/', 1)[-1])


def reserve_doi(token, article_id):
    result = request(token, 'POST',
                     '%s/account/articles/%d/reserve_doi' % (API, article_id))
    return result['doi']


def file_md5(path):
    digest = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def upload(token, article_id, path):
    """Upload one file to an article, part by part."""
    size = os.path.getsize(path)
    print('  hashing %s (%s)' % (os.path.basename(path), human(size)))
    md5 = file_md5(path)

    created = request(token, 'POST', '%s/account/articles/%d/files'
                      % (API, article_id),
                      body=dict(name=os.path.basename(path), md5=md5, size=size))
    file_url = created['location']

    # figshare hands back a second, storage-side url that lists the parts
    upload_url = request(token, 'GET', file_url)['upload_url']
    parts = request(token, 'GET', upload_url)['parts']

    with open(path, 'rb') as f:
        for part in parts:
            f.seek(part['startOffset'])
            chunk = f.read(part['endOffset'] - part['startOffset'] + 1)
            request(token, 'PUT', '%s/%d' % (upload_url, part['partNo']),
                    raw=chunk)
            print('\r  uploaded part %d/%d' % (part['partNo'], len(parts)),
                  end='', flush=True)
    print()

    request(token, 'POST', file_url)
    return md5, size


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--archive', default=DEFAULT_ARCHIVE)
    parser.add_argument('--token-file', default=DEFAULT_TOKEN_FILE)
    parser.add_argument('--article', type=int, default=None,
                        help='upload into this existing article instead of '
                             'creating a new one')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    if not os.path.isfile(args.archive):
        sys.exit('No archive at %s.  Run scripts/package_data.py first.'
                 % args.archive)

    if args.dry_run:
        print('Would deposit %s (%s)'
              % (args.archive, human(os.path.getsize(args.archive))))
        print('  title:   %s' % TITLE)
        print('  license: %d (CC BY 4.0), type %s, categories %s'
              % (LICENSE, DEFINED_TYPE, CATEGORIES))
        print('  as a %s' % ('new private article, with a reserved DOI'
                             if args.article is None
                             else 'new file on article %d' % args.article))
        print('  token:   %s (%s)'
              % (args.token_file,
                 'present' if os.path.isfile(args.token_file) else 'MISSING'))
        return

    token = read_token(args.token_file)

    article_id = args.article
    if article_id is None:
        article_id = create_article(token)
        print('Created private article %d' % article_id)
        print('Reserved DOI: %s' % reserve_doi(token, article_id))
    else:
        print('Using existing article %d' % article_id)

    md5, size = upload(token, article_id, args.archive)
    print('Uploaded %s, md5 %s, %d bytes' % (os.path.basename(args.archive),
                                             md5, size))
    print('\nStill private.  Review it at '
          'https://figshare.com/account/articles/%d' % article_id)
    print('Check the authors list before publishing -- figshare puts the token '
          'owner down as sole author -- and note that publishing cannot be '
          'undone.')


if __name__ == '__main__':
    main()
