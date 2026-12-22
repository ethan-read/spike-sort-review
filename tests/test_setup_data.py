import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from spike_review.setup_data import digest, install


class SetupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.downloads = Path(temp.name) / "My Downloads"
        self.downloads.mkdir()
        self.root = Path(temp.name) / "Review Data"

    def bundle(self, name, content=b"example"):
        path = self.downloads / (name + ".zip")
        with ZipFile(path, "w") as z:
            z.writestr(name + "/wire/data.h5", content)
            index = {"wire/data.h5": hashlib.sha256(content).hexdigest()}
            z.writestr(name + "/checksums.json", json.dumps(index))
        return path

    def test_core_then_optional_files(self):
        core = self.bundle("core")
        (self.downloads / "SHA256SUMS.txt").write_text(
            digest(core) + "  core.zip\n" + "0" * 64 + "  traces-subject-2-si.zip\n"
        )
        install(self.downloads, self.root)
        install(self.downloads, self.root)
        self.assertTrue(core.exists())
        core.unlink()
        self.bundle("traces-subject-1-lrr")
        notes = self.downloads / "shared-notes.json"
        notes.write_text('{"schema":1,"notes":[]}')
        install(self.downloads, self.root)
        self.assertEqual((self.root / notes.name).read_bytes(), notes.read_bytes())
        for name in ("core", "traces-subject-1-lrr"):
            self.assertEqual(
                (self.root / name / "wire/data.h5").read_bytes(), b"example"
            )

    def test_wrong_hash_and_conflicting_version(self):
        self.bundle("core")
        sums = self.downloads / "SHA256SUMS.txt"
        sums.write_text("0" * 64 + "  core.zip\n")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            install(self.downloads, self.root)
        self.assertFalse((self.root / "core").exists())
        sums.unlink()
        install(self.downloads, self.root)
        self.bundle("core", b"different")
        with self.assertRaisesRegex(ValueError, "Different data"):
            install(self.downloads, self.root)
        self.assertEqual((self.root / "core/wire/data.h5").read_bytes(), b"example")

    def test_invalid_member(self):
        with ZipFile(self.downloads / "core.zip", "w") as z:
            z.writestr("core/../escape", b"bad")
        with self.assertRaisesRegex(ValueError, "Unexpected archive"):
            install(self.downloads, self.root)
        self.assertEqual(list(self.root.iterdir()), [])
