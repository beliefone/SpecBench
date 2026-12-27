"""Tiny, offline snapshots for the fetcher and demo startup checks."""

import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from specbench import demo, fetch


def sha(data):
    return hashlib.sha256(data).hexdigest()


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.enterContext(patch.dict(os.environ, {"LAB": work.name}))
        self.model = "1.7B"
        self.root = Path(work.name).resolve() / ("Qwen3-" + self.model)
        self.config = b'{"vocab_size": 32}'
        self.shards = {"first.safetensors": b"four", "second.safetensors": b"two"}
        weights = {k: (len(v), sha(v)) for k, v in self.shards.items()}
        files = {"config.json": sha(self.config)}
        self.enterContext(patch.dict(fetch.MODELS, {self.model: ("rev", weights)}))
        self.enterContext(patch.dict(fetch.CONFIG_FILES, {self.model: files}))

    def populate(self):
        self.root.mkdir()
        (self.root / "config.json").write_bytes(self.config)
        for filename, data in self.shards.items():
            (self.root / filename).write_bytes(data)

    def test_offline_check_does_not_create_missing_directory(self):
        with self.assertRaisesRegex(ValueError, "Missing model file"):
            fetch.check_snapshot(self.model)
        self.assertFalse(self.root.exists())

    def test_demo_rejects_incomplete_multishard_and_changed_config(self):
        self.populate()
        demo.local_model(self.model)
        second = self.root / "second.safetensors"
        second.unlink()
        with self.assertRaisesRegex(ValueError, "second.safetensors"):
            demo.local_model(self.model)
        second.write_bytes(b"t")
        with self.assertRaisesRegex(ValueError, "file size"):
            demo.local_model(self.model)
        second.write_bytes(b"two")
        config = self.root / "config.json"
        config.write_bytes(b'{"vocab_size": 33}')
        with self.assertRaisesRegex(ValueError, "config.json"):
            demo.local_model(self.model)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            fetch.download(self.model, 1)
        self.assertEqual(config.read_bytes(), b'{"vocab_size": 33}')

    def test_full_hash_catches_same_length_damage(self):
        self.populate()
        self.assertEqual(fetch.check_snapshot(self.model), self.root)
        path = self.root / "first.safetensors"
        path.write_bytes(b"xxxx")
        fetch.check_snapshot(self.model, hash_weights=False)
        with self.assertRaisesRegex(ValueError, "first.safetensors"):
            fetch.check_snapshot(self.model)
        with self.assertRaisesRegex(ValueError, "first.safetensors"):
            fetch.download(self.model, 1)
        self.assertEqual(path.read_bytes(), b"xxxx")

    def test_incorrect_response_is_never_installed(self):
        self.root.mkdir()
        dest = self.root / "config.json"
        payload = b'{"detail":"HTTP error"}'

        def fake_curl(args, check):
            self.assertTrue(check)
            Path(args[args.index("-o") + 1]).write_bytes(payload)

        with patch.object(fetch.subprocess, "run", side_effect=fake_curl) as curl:
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                fetch.fetch_config(dest, "mock", sha(self.config))
            self.assertEqual(list(self.root.iterdir()), [])
            payload = self.config
            fetch.fetch_config(dest, "mock", sha(self.config))
            fetch.fetch_config(dest, "mock", sha(self.config))
            self.assertEqual(curl.call_count, 2)
        self.assertEqual(dest.read_bytes(), self.config)

    def test_invalid_arguments_fail_before_fetching(self):
        with self.assertRaisesRegex(ValueError, "Unknown shard"):
            fetch.download(self.model, 1, "wrong")
        with self.assertRaisesRegex(ValueError, "worker"):
            fetch.download(self.model, 0)
        self.assertFalse(self.root.exists())

    def test_oversized_partial_is_preserved(self):
        path = self.root.parent / "partial"
        path.write_bytes(b"four")
        with self.assertRaisesRegex(ValueError, "Oversized"):
            fetch.part("mock", path, 2, 5, 10)
        self.assertEqual(path.read_bytes(), b"four")


if __name__ == "__main__":
    unittest.main()
