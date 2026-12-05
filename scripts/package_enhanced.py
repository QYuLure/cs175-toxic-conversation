"""Package full weights as two GitHub Release assets, each below 2 GiB."""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def package(name, folders):
    destination = ROOT / 'deliverables'
    destination.mkdir(exist_ok=True)
    files = sorted(p for folder in folders for p in (ROOT / folder).rglob('*')
                   if p.is_file() and '.cache' not in p.parts and not p.name.endswith('.pt'))
    manifest = {'asset': name + '.zip', 'release': 'models-v2',
                'repository': 'QYuLure/cs175-toxic-conversation', 'files': [
                    {'path': str(p.relative_to(ROOT)), 'bytes': p.stat().st_size,
                     'sha256': digest(p)} for p in files]}
    archive = destination / manifest['asset']
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_STORED) as bundle:
        for p in files:
            bundle.write(p, p.relative_to(ROOT))
    assert archive.stat().st_size < 2 * 1024 ** 3, 'GitHub asset exceeds 2 GiB'
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
    manifest.update(bytes=archive.stat().st_size, sha256=digest(archive))
    (ROOT / 'deployment' / (name + '.json')).write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'{archive.name}: {archive.stat().st_size:,} bytes', flush=True)


if __name__ == '__main__':
    package('cs175-models-v2', ['models/enhanced', 'models/current_toxicity', 'models/bert_tokenizer'])
    package('cs175-models-v1', ['models/final'])
