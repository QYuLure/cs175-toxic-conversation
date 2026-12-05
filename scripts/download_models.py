"""Install checksum-verified Release weights. Private repos require GITHUB_TOKEN."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            redirected.remove_header('Authorization')
        return redirected


def install(archive, manifest, root=ROOT):
    if digest(archive) != manifest['sha256']:
        raise ValueError('Archive checksum mismatch; no files were installed.')
    expected = {item['path']: item for item in manifest['files']}
    with zipfile.ZipFile(archive) as bundle, tempfile.TemporaryDirectory(dir=root) as temporary:
        names = bundle.namelist()
        if len(names) != len(set(names)) or set(names) != set(expected):
            raise ValueError('Unexpected or duplicate archive entries')
        stage = Path(temporary)
        for name in names:
            target = (root / name).resolve()
            if not target.is_relative_to((root / 'models').resolve()):
                raise ValueError('Unsafe model path')
            info = bundle.getinfo(name)
            if info.file_size != expected[name]['bytes']:
                raise ValueError('Model size mismatch')
            staged = stage / name
            staged.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(name) as source, staged.open('wb') as output:
                shutil.copyfileobj(source, output, 8 * 1024 * 1024)
            if digest(staged) != expected[name]['sha256']:
                raise ValueError(f'Model checksum mismatch: {name}')
        for name in names:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (stage / name).replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='Install an already downloaded zip')
    parser.add_argument('--version', choices=['v1', 'v2'], default='v2')
    args = parser.parse_args()
    manifest = json.loads((ROOT/'deployment'/f'cs175-models-{args.version}.json').read_text())
    if all((ROOT/f['path']).is_file() and digest(ROOT/f['path']) == f['sha256'] for f in manifest['files']):
        print('All model files already installed and verified.'); return
    if args.archive:
        install(args.archive, manifest); print('Models installed and verified.'); return
    token = os.environ.get('GITHUB_TOKEN')
    headers = {'User-Agent': 'cs175-model-downloader', 'Accept': 'application/vnd.github+json'}
    if token:
        headers['Authorization'] = f'Bearer {token}'
    opener = urllib.request.build_opener(SafeRedirect())
    api = f"https://api.github.com/repos/{manifest['repository']}/releases/tags/{manifest['release']}"
    with opener.open(urllib.request.Request(api, headers=headers), timeout=60) as response:
        release = json.load(response)
    asset = next(a for a in release['assets'] if a['name'] == manifest['asset'])
    headers['Accept'] = 'application/octet-stream'
    with tempfile.TemporaryDirectory() as temporary:
        archive = Path(temporary) / manifest['asset']
        with opener.open(urllib.request.Request(asset['url'], headers=headers), timeout=120) as source, archive.open('wb') as output:
            shutil.copyfileobj(source, output, 8 * 1024 * 1024)
        install(archive, manifest)
    print('Models installed and verified.')


if __name__ == '__main__':
    main()
