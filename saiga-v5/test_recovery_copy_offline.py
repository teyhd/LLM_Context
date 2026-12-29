"""Exercise external-copy boundaries using only synthetic sealed checkpoint trees."""
from contextlib import contextmanager
import errno
import os
from pathlib import Path
import shutil
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock

import recovery_copy as copy
import sft_quality as q


@contextmanager
def in_dir(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class RecoveryCopyOffline(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.source = root / "source"
        self.mount = root / "backup"
        self.mount.mkdir(mode=0o700)
        self.restore_root = root / "restore"
        self.run = Path("models/saiga_v5_recovery_fixture")
        self.best = self.run / "checkpoint-250"
        self.latest = self.run / "checkpoint-500"
        self.total = 1000
        self.contract = {"fixture": "synthetic input contract"}
        (self.source / self.run).mkdir(parents=True, mode=0o700)
        self.final = self.mount / (self.run.name + "-" + self.latest.name)
        with in_dir(self.source):
            q.write_json(self.run / "input_contract.json", self.contract)
            q.write_json(self.run / "baseline.json", {"eval_loss": 3.0})
            for folder, step in ((self.best, 250), (self.latest, 500)):
                folder.mkdir(mode=0o700)
                for name in q.STATE:
                    (folder / name).write_bytes(f"synthetic {step} {name}\n".encode())
                q.write_json(folder / "trainer_state.json", {
                    "global_step": step, "max_steps": self.total,
                    "best_model_checkpoint": str(self.best), "best_global_step": 250,
                    "best_metric": 2.0,
                })
                (folder / "training_args.bin").write_bytes(b"synthetic optional metadata")
                q.write_json(folder / "complete.json", q.checkpoint_digest(folder))
            (self.run / "local-only.log").write_text("not part of any seal")
            self.latest_pin = q.sha(self.latest / "complete.json")
            self.best_pin = q.sha(self.best / "complete.json")
            paths = [self.run / name for name in ("input_contract.json", "baseline.json")]
            paths += [folder / name for folder in (self.best, self.latest)
                      for name in (*q.STATE, "training_args.bin", "complete.json")]
            self.expected = {str(path): q.sha(path) for path in paths}

    @contextmanager
    def fake_volume(self, *, mounted=True, separate=True, free=2**31, uid=None):
        original_stat = Path.stat
        source_device = original_stat(self.source / self.latest).st_dev

        def fake_stat(path, *args, **kwargs):
            info = original_stat(path, *args, **kwargs)
            if path != self.mount:
                return info
            fields = list(info)
            fields[stat.ST_DEV] = source_device + int(separate)
            if uid is not None:
                fields[stat.ST_UID] = uid
            return os.stat_result(fields)

        with mock.patch.object(Path, "stat", autospec=True, side_effect=fake_stat), \
                mock.patch.object(Path, "is_mount", autospec=True,
                                  side_effect=lambda path: path == self.mount and mounted), \
                mock.patch.object(copy.shutil, "disk_usage", return_value=SimpleNamespace(free=free)):
            yield

    def capture(self, mount=None, **options):
        with in_dir(self.source), self.fake_volume(**options):
            return copy.capture(self.latest, self.latest_pin, self.mount if mount is None else mount)

    def assert_no_publication(self):
        self.assertEqual(list(self.mount.iterdir()), [])

    def assert_manifest(self, pin):
        proof = self.final / "proof.json"
        self.assertEqual(q.sha(proof), pin)
        self.assertEqual(q.read(proof), self.expected)
        for path, digest in self.expected.items():
            self.assertEqual(q.sha(self.final / path), digest, path)

    def resume_proof(self, root):
        plan = {"resume_from": str(self.latest),
                "resume_sha256": self.latest_pin, "resume_best_sha256": self.best_pin}
        with in_dir(root):
            return q.resume_proof(str(self.latest), self.run, self.contract, self.total, plan)

    def test_capture_and_restore_in_fresh_tree_without_original(self):
        pin = self.capture()
        self.assert_manifest(pin)
        self.assertEqual({str(path.relative_to(self.final)) for path in self.final.rglob("*") if path.is_file()},
                         {*self.expected, "proof.json"})
        self.assertEqual(set(self.mount.iterdir()), {self.final})
        (self.source / self.run).rename(self.source / "quarantined")
        shutil.copytree(self.final / self.run, self.restore_root / self.run)
        proof = self.resume_proof(self.restore_root)
        self.assertEqual(proof["step"], 500)
        self.assertEqual(proof["path"], str(self.restore_root / self.latest))
        self.assertEqual(proof["best_path"], str(self.restore_root / self.best))
        self.assertEqual(proof["resume_sha256"], self.latest_pin)
        self.assertEqual(proof["resume_best_sha256"], self.best_pin)

    def test_rejects_unmounted_same_device_and_redirected_destinations(self):
        alias = self.mount.parent / "alias"
        alias.symlink_to(self.mount, target_is_directory=True)
        for mount, options in ((None, {"mounted": False}), (None, {"separate": False}),
                               (Path("../backup"), {}), (alias, {})):
            with self.subTest(mount=mount, options=options):
                with self.assertRaisesRegex(ValueError, "separate mounted volume required"):
                    self.capture(mount, **options)
                self.assert_no_publication()

    def test_rejects_unapproved_owner_permissions_and_capacity(self):
        with self.assertRaisesRegex(ValueError, "backup root must be private"):
            self.capture(uid=os.getuid() + 1)
        self.mount.chmod(0o750)
        with self.assertRaisesRegex(ValueError, "backup root must be private"):
            self.capture()
        self.mount.chmod(0o700)
        with self.assertRaisesRegex(ValueError, "low backup space"):
            self.capture(free=2**30)
        self.assert_no_publication()

    def test_existing_copy_or_dangling_symlink_is_not_overwritten(self):
        self.final.symlink_to(self.mount / "missing")
        with self.assertRaisesRegex(ValueError, "snapshot already exists"):
            self.capture()
        self.assertTrue(self.final.is_symlink())
        self.final.unlink()
        pin = self.capture()
        with self.assertRaisesRegex(ValueError, "snapshot already exists"):
            self.capture()
        self.assert_manifest(pin)
        self.assertEqual(set(self.mount.iterdir()), {self.final})

    def test_interrupted_write_discards_staging_and_allows_retry(self):
        def interrupted(src, out, **_):
            out.write(src.read(1))
            raise OSError(errno.ENOSPC, "synthetic write interrupted")

        with mock.patch.object(copy.shutil, "copyfileobj", side_effect=interrupted):
            with self.assertRaisesRegex(OSError, "synthetic write interrupted"):
                self.capture()
        self.assert_no_publication()
        self.assert_manifest(self.capture())

    def test_silent_short_write_is_rejected(self):
        def truncate(src, out, **_):
            out.write(src.read(1))

        with mock.patch.object(copy.shutil, "copyfileobj", side_effect=truncate):
            with self.assertRaisesRegex(ValueError, "copy verification failed"):
                self.capture()
        self.assert_no_publication()

    def test_source_drift_after_transfer_blocks_publication(self):
        transfer = copy.transfer

        def transfer_then_change(files, target):
            transfer(files, target)
            (self.best / "optimizer.pt").write_bytes(b"changed after transfer")

        with mock.patch.object(copy, "transfer", side_effect=transfer_then_change):
            with self.assertRaisesRegex(ValueError, "checkpoint failed integrity verification"):
                self.capture()
        self.assert_no_publication()

    def test_staging_sync_failure_does_not_publish(self):
        with mock.patch.object(copy, "sync_dir", side_effect=OSError(errno.EIO, "synthetic staging sync failure")):
            with self.assertRaisesRegex(OSError, "synthetic staging sync failure"):
                self.capture()
        self.assert_no_publication()

    def test_mount_sync_failure_after_rename_requires_reconciliation(self):
        sync = copy.sync_dir

        def fail_last_sync(path):
            if Path(path) == self.mount:
                raise OSError(errno.EIO, "synthetic mount sync failure")
            sync(path)

        with mock.patch.object(copy, "sync_dir", side_effect=fail_last_sync):
            with self.assertRaisesRegex(OSError, "synthetic mount sync failure"):
                self.capture()
        self.assertEqual(set(self.mount.iterdir()), {self.final})
        self.assertEqual(q.read(self.final / "proof.json"), self.expected)
        self.resume_proof(self.final)
        with in_dir(self.source), self.fake_volume():
            pin = copy.reconcile(self.latest, self.latest_pin, self.mount)
            self.assertEqual(pin, q.sha(self.final / "proof.json"))
            (self.final / "proof.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "proof digest"):
                copy.reconcile(self.latest, self.latest_pin, self.mount)
        with self.assertRaisesRegex(ValueError, "snapshot already exists"):
            self.capture()

    def test_reverification_rejects_incomplete_or_substituted_checkpoints(self):
        self.capture()
        target = self.final / self.latest / "scheduler.pt"
        original = target.read_bytes()
        target.unlink()
        with self.assertRaisesRegex(ValueError, "incomplete checkpoint"):
            self.resume_proof(self.final)
        target.write_bytes(original)
        target = self.final / self.best / "optimizer.pt"
        original = target.read_bytes()
        target.write_bytes((self.final / self.latest / "optimizer.pt").read_bytes())
        with self.assertRaisesRegex(ValueError, "checkpoint failed integrity verification"):
            self.resume_proof(self.final)
        target.write_bytes(original)
        self.resume_proof(self.final)

    def test_detached_copy_requires_trusted_proof_and_canonical_members(self):
        digest = self.capture()
        self.source.rename(self.source.with_name('offline'))

        def verify(pin):
            return copy.verify_tree(self.final, self.latest, self.latest_pin, pin)

        self.assertEqual(verify(digest), digest)
        with self.assertRaisesRegex(ValueError, "proof digest"):
            verify("0" * 64)
        stray = self.final / "surprise"
        stray.mkdir()
        with self.assertRaisesRegex(ValueError, "unexpected snapshot entry"):
            verify(digest)
        stray.rmdir()
        (self.final / self.best / "optimizer.pt").write_bytes(b"corruption")
        with self.assertRaisesRegex(ValueError, "integrity"):
            verify(digest)

    def test_publication_corruption_is_never_acknowledged(self):
        publish = copy.publish

        def corrupt_final(parent, source, destination):
            publish(parent, source, destination)
            (destination / "proof.json").write_bytes(b"{}")

        with mock.patch.object(copy, "publish", side_effect=corrupt_final):
            with self.assertRaisesRegex(ValueError, "proof digest"):
                self.capture()
        self.assertTrue(self.final.is_dir())
        with self.assertRaisesRegex(ValueError, "snapshot already exists"):
            self.capture()

    def test_capture_rejects_target_drift_after_per_file_checks(self):
        transfer = copy.transfer
        altered = False

        def transfer_then_corrupt(files, target):
            nonlocal altered
            transfer(files, target)
            (target / self.best / "optimizer.pt").write_bytes(b"corrupted after the per-file hash")
            altered = True

        try:
            with mock.patch.object(copy, "transfer", side_effect=transfer_then_corrupt):
                self.capture()
        except ValueError:
            self.assertTrue(altered)
            self.assert_no_publication()
        else:
            self.assertTrue(altered)
            with self.assertRaisesRegex(ValueError, "checkpoint failed integrity verification"):
                self.resume_proof(self.final)
            self.fail("capture returned success for a copy that the resume verifier rejects")

    def test_capture_does_not_replace_destination_created_before_rename(self):
        sync = copy.sync_dir
        created = False

        def concurrent_destination(path):
            nonlocal created
            stage = Path(path)
            if stage.parent == self.mount and stage.name.startswith(".copy-"):
                self.final.mkdir()
                created = True
            sync(path)

        try:
            with mock.patch.object(copy, "sync_dir", side_effect=concurrent_destination):
                self.capture()
        except (FileExistsError, ValueError):
            self.assertTrue(created)
            self.assertEqual(list(self.final.iterdir()), [])
        else:
            self.assertTrue(created)
            self.fail("capture silently replaced a destination created after the initial existence check")
