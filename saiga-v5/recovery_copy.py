"""Explicit offline snapshot of sealed V5 optimizer states. No host discovery or uploads."""
import argparse
from contextlib import chdir
import ctypes
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import sft_quality as q


def require(ok, message):
    if not ok:
        raise ValueError(message)


def transfer(files, destination):
    # Validate exactly the files the trainer is allowed to reload. Do not copy run logs,
    # the prompt/notification spool, dataset or arbitrary unsealed metadata.
    for source, expected in files.items():
        target = destination / source
        target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with q._checkpoint_file(source).open("rb") as src, target.open("xb") as out:
            shutil.copyfileobj(src, out, length=1024**2)
            out.flush()
            os.fsync(out.fileno())
        require(q.sha(target) == expected, "copy verification failed")


def inventory(point, expected):
    q.validate_resume_path(str(point), point.parent)
    require(isinstance(expected, str) and re.fullmatch("[0-9a-f]{64}", expected), "invalid checkpoint seal")
    run = point.parent
    q._checkpoint_path(point, canonical=True)
    state, pin = q.verify_checkpoint(point, expected)
    # Absolute paths would silently depend on the original machine during a restore.
    q.validate_resume_path(state["best_model_checkpoint"], run)
    contract = q._checkpoint_json(run / "input_contract.json")[0]
    proof = q.resume_proof(str(point), run, contract, state["max_steps"])
    require(pin == proof["resume_sha256"], "checkpoint changed during capture")
    files = {run / k: q.sha(run / k) for k in ("input_contract.json", "baseline.json")}
    best = Path(state["best_model_checkpoint"]).absolute()
    require(best.parent == run.resolve(), "foreign best")
    for checkpoint, seal_pin in ((point, pin), (run / best.name, proof["resume_best_sha256"])):
        seal = checkpoint / "complete.json"
        data, actual = q._checkpoint_json(seal)
        require(seal_pin == actual, "seal drift")
        files[seal] = seal_pin
        for key in q.STATE + tuple(q.CHECKPOINT_EXTRAS):
            if key in data:
                files[checkpoint / key] = data[key]
        for key, name in (("input_contract_sha256", "input_contract.json"), ("baseline_sha256", "baseline.json")):
            require(files[run / name] == data[key], "changed run inputs")
    return files


def snapshot_path(mount, point):
    q.validate_resume_path(str(point), point.parent)
    require(mount.is_absolute() and mount.resolve() == mount and mount.is_mount(),
            "separate mounted volume required")
    require(mount.stat().st_uid == os.getuid() and not mount.stat().st_mode & 0o077,
            "backup root must be private")
    return mount / (point.parent.name + "-" + point.name)


def verify_tree(directory, point, seal, proof_sha):
    """Reconstruct the copy inventory with no dependency on the source tree."""
    require(isinstance(proof_sha, str) and re.fullmatch("[0-9a-f]{64}", proof_sha), "invalid proof digest")
    q._checkpoint_path(directory, canonical=True)
    require(not directory.stat().st_mode & 0o077, "snapshot must be private")
    # Standalone, single-threaded tool. Trainer paths are relative to the project root.
    with chdir(directory):
        proof, digest = q._checkpoint_json(Path("proof.json"))
        require(digest == proof_sha, "proof digest mismatch")
        files = inventory(point, seal)
        require({str(k): v for k, v in files.items()} == proof, "snapshot inventory mismatch")
        required = {Path("proof.json"), *files}
        required.update(p for f in files for p in f.parents if p != Path("."))
        # Reject stray metadata, links and extra points, including empty directories.
        for folder in {Path("."), *(p.parent for p in required)}:
            require(set(folder.iterdir()) == {p for p in required if p.parent == folder},
                    "unexpected snapshot entry")
        require(q.sha(q._checkpoint_file(Path("proof.json"))) == digest, "proof changed during verification")
    return digest


def publish(parent, source, destination):
    # Same atomic no-replace contract as the VR importer. Plain rename can clobber an empty directory.
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "linux":
        rename, flag = getattr(libc, "renameat2", None), 1
    elif sys.platform == "darwin":
        rename, flag = getattr(libc, "renameatx_np", None), 4
    else:
        rename = None
    if rename is None:
        raise OSError(errno.ENOTSUP, "atomic no-replace rename unavailable")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if rename(fd, os.fsencode(source.name), fd, os.fsencode(destination.name), flag):
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code), destination.name)
        os.fsync(fd)
    finally:
        os.close(fd)


def proof_bytes(files):
    return json.dumps({str(p): h for p, h in files.items()}, sort_keys=True).encode("ascii")


def reconcile(point, seal, mount):
    # A power loss after publication may prevent the operator receiving the digest.
    # Trust the reviewed source seal, never an untrusted copy of proof.json.
    files = inventory(point, seal)
    final = snapshot_path(mount, point)
    require(mount.stat().st_dev != point.stat().st_dev, "separate mounted volume required")
    digest = verify_tree(final, point, seal, hashlib.sha256(proof_bytes(files)).hexdigest())
    require(files == inventory(point, seal), "source changed during reconciliation")
    sync_dir(mount)
    return digest


def capture(point, seal, mount):
    files = inventory(point, seal)
    final = snapshot_path(mount, point)
    require(mount.stat().st_dev != point.stat().st_dev, "separate mounted volume required")
    require(not os.path.lexists(final), "snapshot already exists")
    require(shutil.disk_usage(mount).free >= 2**30 + sum(p.stat().st_size for p in files), "low backup space")
    with tempfile.TemporaryDirectory(dir=mount, prefix=".copy-") as work:
        target = Path(work)
        transfer(files, target)
        proof = proof_bytes(files)
        proof_sha = hashlib.sha256(proof).hexdigest()
        with (target / "proof.json").open("xb") as out:
            out.write(proof)
            out.flush()
            os.fsync(out.fileno())
        require(files == inventory(point, seal), "source changed during copy")
        for folder, _, _ in os.walk(target, topdown=False):
            sync_dir(folder)
        verify_tree(target, point, seal, proof_sha)
        publish(mount, target, final)
        sync_dir(mount)
    return verify_tree(final, point, seal, proof_sha)


def sync_dir(folder):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point", type=Path, required=True)
    parser.add_argument("--seal-sha256", required=True)
    parser.add_argument("--approved-mount", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="read the copy without accessing source checkpoints")
    mode.add_argument("--reconcile", action="store_true", help="verify an existing copy against the sealed original")
    parser.add_argument("--proof-sha256", help="digest saved separately at capture time, required for --verify-only")
    args = parser.parse_args()
    os.umask(0o077)
    if args.verify_only != (args.proof_sha256 is not None):
        parser.error("--verify-only and --proof-sha256 must be used together")
    if args.verify_only:
        directory = snapshot_path(args.approved_mount, args.point)
        print("Verified copy proof SHA256:", verify_tree(directory, args.point, args.seal_sha256, args.proof_sha256))
        sys.exit(0)
    lock = os.open(".", os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        action = reconcile if args.reconcile else capture
        print("Verified snapshot proof SHA256:", action(args.point, args.seal_sha256, args.approved_mount))
    finally:
        os.close(lock)
