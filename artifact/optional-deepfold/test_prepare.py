"""Safety and identity checks for the optional external-source preparation."""
import os
from pathlib import Path
import tempfile
import unittest

import prepare


class PreparationTests(unittest.TestCase):
    def test_wrong_archive_rejected(self):
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            prepare.archive_files(b"not the pinned upstream archive")

    def test_repository_cache_rejected(self):
        with self.assertRaisesRegex(ValueError, "outside the artifact"):
            prepare.require_external(prepare.HERE / "downloaded-source")

    @unittest.skipUnless(os.environ.get("DEEPFOLD_TEST_ARCHIVE"), "requires exact upstream archive outside the repository")
    def test_reconstruction_and_modified_cache_rejected(self):
        archive = Path(os.environ["DEEPFOLD_TEST_ARCHIVE"])
        with tempfile.TemporaryDirectory(prefix="optional-deepfold-test-") as directory:
            cache = Path(directory) / "prepared"
            first = prepare.prepare(cache, archive)
            self.assertEqual(prepare.check_cache(cache), first)
            self.assertEqual(prepare.prepare(cache, archive), first)
            for name, item in prepare.SPEC["integration_changes"].items():
                self.assertEqual(prepare.sha((cache / "source" / name).read_bytes()), item["after_sha256"])
            self.assertEqual((cache / "harness/src/main.rs").read_bytes(), (prepare.HERE / "benchmark.rs").read_bytes())
            target = cache / "source/poly_commit/src/deepfold.rs"
            target.write_bytes(target.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "cache was modified"):
                prepare.prepare(cache, archive)

    @unittest.skipUnless(os.environ.get("DEEPFOLD_TEST_ARCHIVE"), "requires exact upstream archive outside the repository")
    def test_extra_upstream_file_rejected(self):
        with tempfile.TemporaryDirectory(prefix="optional-deepfold-test-") as directory:
            cache = Path(directory) / "prepared"
            prepare.prepare(cache, Path(os.environ["DEEPFOLD_TEST_ARCHIVE"]))
            (cache / "source/unrecorded.rs").write_text("// unrecorded\n")
            with self.assertRaisesRegex(ValueError, "file set was modified"):
                prepare.check_cache(cache)


if __name__ == "__main__":
    unittest.main()
