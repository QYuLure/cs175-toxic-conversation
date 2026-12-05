"""Reject corrupted or unsafe release archives before installing any weights."""
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from download_models import digest, install


class ModelInstallTests(unittest.TestCase):
    def fixture(self, root, name='models/test/weight.bin'):
        archive = root / 'fixture.zip'
        with zipfile.ZipFile(archive, 'w') as bundle:
            bundle.writestr(name, b'fixture')
        import hashlib
        manifest = {'sha256': digest(archive), 'files': [
            {'path': name, 'bytes': 7, 'sha256': hashlib.sha256(b'fixture').hexdigest()}]}
        return archive, manifest

    def test_verified_install_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive, manifest = self.fixture(root)
            install(archive, manifest, root)
            self.assertEqual((root/'models/test/weight.bin').read_bytes(), b'fixture')
            manifest['sha256'] = 'wrong'
            with self.assertRaises(ValueError): install(archive, manifest, root)

    def test_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive, manifest = self.fixture(root, '../outside.bin')
            with self.assertRaises(ValueError): install(archive, manifest, root)

    def test_bad_member_hash_is_not_installed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive, manifest = self.fixture(root)
            manifest['files'][0]['sha256'] = 'wrong'
            with self.assertRaises(ValueError): install(archive, manifest, root)
            self.assertFalse((root/'models/test/weight.bin').exists())
