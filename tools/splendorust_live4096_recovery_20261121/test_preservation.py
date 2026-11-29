"""Mutation counterexamples for the original-evidence preservation verifier."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from . import preservation as p


class PreservationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_root, self.old_original = p.ROOT, p.ORIGINAL
        p.ROOT = Path(self.tmp.name)
        p.ORIGINAL = p.ROOT / 'original'
        p.ORIGINAL.mkdir()
        self.file = p.ORIGINAL / 'saved_game.json'
        self.file.write_bytes(b'original')
        self.row = dict(path='original/saved_game.json', bytes=8, sha256=p.file_sha(self.file))
        self.manifest = p.ROOT / 'inventory.jsonl.gz'
        self.write_manifest([self.row])

    def tearDown(self):
        p.ROOT, p.ORIGINAL = self.old_root, self.old_original
        self.tmp.cleanup()

    def write_manifest(self, rows):
        with gzip.open(self.manifest, 'wt', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row)+'\n')

    def test_unchanged_original_passes(self):
        self.assertEqual(p.verify_inventory(self.manifest)['files'], 1)

    def test_same_length_modified_game_rejected(self):
        self.file.write_bytes(b'modified')
        with self.assertRaisesRegex(ValueError, 'bytes changed'):
            p.verify_inventory(self.manifest)

    def test_deleted_game_rejected(self):
        self.file.unlink()
        with self.assertRaises(FileNotFoundError):
            p.verify_inventory(self.manifest)

    def test_extra_game_rejected(self):
        (p.ORIGINAL/'replacement_game.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Exact preserved original inventory'):
            p.verify_inventory(self.manifest)

    def test_duplicate_original_rejected(self):
        self.write_manifest([self.row, self.row])
        with self.assertRaisesRegex(ValueError, 'duplicate inventory'):
            p.verify_inventory(self.manifest)

    def test_manifest_path_escape_rejected(self):
        (p.ROOT/'elsewhere').write_bytes(b'original')
        self.write_manifest([dict(self.row,path='original/../elsewhere')])
        with self.assertRaisesRegex(ValueError, 'within original output'):
            p.verify_inventory(self.manifest)


if __name__ == '__main__':
    unittest.main()
