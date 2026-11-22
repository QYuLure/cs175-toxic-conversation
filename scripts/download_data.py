"""Download the pinned official CGA-WIKI archive and verify it before extraction."""
import hashlib
from pathlib import Path
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://zissou.infosci.cornell.edu/convokit/datasets/conversations-gone-awry-corpus/conversations-gone-awry-corpus.zip'
SHA256 = '84e2d1ac60a3269251b5e175e549fc65cec875fdc926f99172b5b70d3ca1b122'


def main():
    raw = ROOT / 'data/raw'
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / 'conversations-gone-awry-corpus.zip'
    if not archive.exists():
        partial = archive.with_suffix('.zip.part')
        print('Downloading official CGA-WIKI archive (~45 MB)...')
        with urllib.request.urlopen(URL, timeout=120) as response, partial.open('wb') as out:
            shutil.copyfileobj(response, out)
        if hashlib.sha256(partial.read_bytes()).hexdigest() != SHA256:
            raise ValueError('Archive checksum changed. Inspect the source before updating the pin.')
        partial.rename(archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError('Local archive checksum mismatch')
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError('Corrupt ZIP')
        for member in z.infolist():
            target = (raw / member.filename).resolve()
            if not target.is_relative_to(raw.resolve()):
                raise ValueError('Unsafe ZIP path')
        z.extractall(raw)
    print(f'Verified and extracted: {raw / "conversations-gone-awry-corpus"}')


if __name__ == '__main__':
    main()
