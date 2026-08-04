"""
Deposit the packaged dataset on Zenodo.

Creates a draft deposition, which comes with a reserved DOI that can be cited
before the record is public, and uploads the archive that ``package_data.py``
built.  Publishing is deliberately not automated: a Zenodo record cannot be
withdrawn once published, so that last step is left to the web interface.

Re-running with ``--deposition`` uploads into an existing draft instead of
creating another one, which is how a corrected archive replaces an earlier one.

Authentication
--------------
Needs a Zenodo personal token with the ``deposit:write`` and ``deposit:actions``
scopes, from <https://zenodo.org/account/settings/applications/tokens/new>.
Put it in a file that only you can read:

    printf '%s' 'YOUR_TOKEN' > ~/.config/zenodo/token
    chmod 600 ~/.config/zenodo/token

The token is never printed, and is not accepted on the command line, so it stays
out of shell history.

Usage
-----
    # what would happen, without touching Zenodo
    python scripts/deposit_zenodo.py --dry-run

    # create the draft, reserve a DOI, upload
    python scripts/deposit_zenodo.py

    # replace the file on a draft that already exists
    python scripts/deposit_zenodo.py --deposition 1234567

    # correct the metadata of a draft, leaving its file alone
    python scripts/deposit_zenodo.py --deposition 1234567 --metadata-only

    # make it public.  This registers the DOI and cannot be undone; the files
    # can no longer be changed except by depositing a new version.
    python scripts/deposit_zenodo.py --deposition 1234567 --publish
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deposit_figshare import DESCRIPTION, KEYWORDS, TITLE  # noqa: E402
from stage_data import human  # noqa: E402

API = 'https://zenodo.org/api'

DEFAULT_TOKEN_FILE = os.path.expanduser('~/.config/zenodo/token')
DEFAULT_ARCHIVE = os.path.expanduser(
    '~/Dropbox/layerDiffPaper/layer-diff-paper-data.tar.gz')

CODE_URL = 'https://github.com/Timothysit/layer-diff-paper-code'

# The manuscript's author list, with the affiliations its superscripts point at.
# Authors carrying two affiliations are given the first, since Zenodo takes only
# one per creator.
SWC = 'Sainsbury Wellcome Centre, University College London'
ION = 'UCL Queen Square Institute of Neurology, University College London'
OPHTH = 'UCL Institute of Ophthalmology, University College London'

CREATORS = [
    dict(name='Sit, Timothy P. H.', affiliation=SWC),
    dict(name='Bimbard, Célian', affiliation=OPHTH),
    dict(name='Lebedeva, Anna', affiliation=SWC),
    dict(name='Carandini, Matteo', affiliation=OPHTH),
    dict(name='Coen, Philip', affiliation=OPHTH),
    dict(name='Harris, Kenneth D.', affiliation=ION),
]

LICENSE = 'cc-by-4.0'


def read_token(path):
    if not os.path.isfile(path):
        sys.exit('No token file at %s.  See the docstring of this script for '
                 'how to create one.' % path)
    if os.stat(path).st_mode & 0o077:
        print('warning: %s is readable by others; chmod 600 it' % path)
    with open(path) as f:
        token = f.read().strip()
    if not token:
        sys.exit('Token file %s is empty.' % path)
    return token


def request(token, method, url, body=None, data=None, size=None):
    """One authenticated call, returning parsed JSON or None."""
    payload = data if data is not None else (
        json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(url, data=payload, method=method)
    req.add_header('Authorization', 'Bearer %s' % token)
    if data is not None:
        req.add_header('Content-Type', 'application/octet-stream')
        req.add_header('Content-Length', str(size))
    elif body is not None:
        req.add_header('Content-Type', 'application/json')

    try:
        with urllib.request.urlopen(req) as response:
            result = response.read()
    except urllib.error.HTTPError as error:
        # Zenodo reports validation problems in the body; no token is echoed
        sys.exit('%s %s failed: %d %s\n%s'
                 % (method, url, error.code, error.reason,
                    error.read().decode('utf-8', 'replace')[:800]))
    return json.loads(result) if result else None


def metadata():
    """Record metadata, as Zenodo's deposit API wants it."""
    return dict(
        title=TITLE,
        upload_type='dataset',
        # Zenodo renders this as HTML, so the paragraphs need marking up
        description=''.join('<p>%s</p>' % block.replace('\n', ' ').strip()
                            for block in DESCRIPTION.split('\n\n') if block.strip()),
        creators=CREATORS,
        keywords=KEYWORDS,
        license=LICENSE,
        access_right='open',
        related_identifiers=[
            dict(identifier=CODE_URL, relation='isSupplementedBy',
                 scheme='url'),
        ],
    )


def create_draft(token):
    """A new draft deposition, returning it in full."""
    draft = request(token, 'POST', '%s/deposit/depositions' % API, body={})
    return request(token, 'PUT', '%s/deposit/depositions/%d'
                   % (API, draft['id']), body=dict(metadata=metadata()))


def upload(token, draft, path):
    """Stream the archive into the deposition's bucket."""
    size = os.path.getsize(path)
    name = os.path.basename(path)
    bucket = draft['links']['bucket']
    print('  uploading %s (%s)' % (name, human(size)))
    with open(path, 'rb') as f:
        return request(token, 'PUT', '%s/%s' % (bucket, name), data=f, size=size)


def reserved_doi(draft):
    """The DOI Zenodo reserves for a draft, wherever this API version puts it."""
    meta = draft.get('metadata', {})
    prereserved = meta.get('prereserve_doi') or {}
    return meta.get('doi') or prereserved.get('doi') or draft.get('doi')


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--archive', default=DEFAULT_ARCHIVE)
    parser.add_argument('--token-file', default=DEFAULT_TOKEN_FILE)
    parser.add_argument('--deposition', type=int, default=None,
                        help='upload into this existing draft instead of '
                             'creating a new one')
    parser.add_argument('--metadata-only', action='store_true',
                        help='rewrite the metadata of an existing draft and '
                             'upload nothing')
    parser.add_argument('--publish', action='store_true',
                        help='make an existing draft public.  Registers the '
                             'DOI; cannot be undone')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    if args.metadata_only and args.deposition is None:
        sys.exit('--metadata-only needs --deposition.')
    if args.publish and args.deposition is None:
        sys.exit('--publish needs --deposition.')

    if not (args.metadata_only or args.publish) and not os.path.isfile(args.archive):
        sys.exit('No archive at %s.  Run scripts/package_data.py first.'
                 % args.archive)

    if args.dry_run:
        print('Would deposit %s (%s)'
              % (args.archive, human(os.path.getsize(args.archive))))
        print('  title:    %s' % TITLE)
        print('  type:     dataset, licence %s' % LICENSE)
        print('  creators: %s' % ', '.join(c['name'] for c in CREATORS))
        print('  as a %s' % ('new draft, with a reserved DOI'
                             if args.deposition is None
                             else 'new file on draft %d' % args.deposition))
        print('  token:    %s (%s)'
              % (args.token_file,
                 'present' if os.path.isfile(args.token_file) else 'MISSING'))
        return

    token = read_token(args.token_file)

    if args.publish:
        record = request(token, 'POST',
                         '%s/deposit/depositions/%d/actions/publish'
                         % (API, args.deposition))
        print('Published record %d' % record['id'])
        print('  DOI:  %s' % record.get('doi'))
        print('  page: %s' % record['links'].get('record_html',
                                                 record['links'].get('html')))
        return

    if args.metadata_only:
        draft = request(token, 'PUT', '%s/deposit/depositions/%d'
                        % (API, args.deposition), body=dict(metadata=metadata()))
        print('Updated draft %d' % draft['id'])
        print('  creators: %s'
              % ', '.join(c['name'] for c in draft['metadata']['creators']))
        print('  DOI:      %s' % (reserved_doi(draft) or '(none)'))
        return

    if args.deposition is None:
        draft = create_draft(token)
        print('Created draft deposition %d' % draft['id'])
        doi = reserved_doi(draft)
        print('Reserved DOI: %s' % (doi or '(none returned; check the web page)'))
    else:
        draft = request(token, 'GET', '%s/deposit/depositions/%d'
                        % (API, args.deposition))
        print('Using existing draft %d' % draft['id'])

    result = upload(token, draft, args.archive)
    print('Uploaded %s, checksum %s' % (result.get('key'),
                                        result.get('checksum')))
    print('\nStill unpublished.  Review it at %s' % draft['links']['html'])
    print('Check the author list and title against the current manuscript '
          'before publishing, and note that publishing cannot be undone.')


if __name__ == '__main__':
    main()
