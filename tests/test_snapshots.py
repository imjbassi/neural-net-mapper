"""Tests for the safe, pickle-free snapshot format."""

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from src.snapshots import (
    FORMAT_NAME,
    FORMAT_VERSION,
    METADATA_KEY,
    VERSION_KEY,
    SnapshotFormatError,
    load_snapshots,
    save_snapshots,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_snapshot(epoch, with_train_loss=True):
    rng = np.random.default_rng(epoch)
    probs = rng.random(3).astype(np.float32)
    probs /= probs.sum()
    snapshot = {
        "epoch": epoch,
        "acts": [rng.random(6).astype(np.float32), probs],
        "weights": [rng.standard_normal((3, 6)).astype(np.float32)],
        "loss_hist": rng.random(epoch).tolist(),
        "acc_hist": rng.random(epoch).tolist(),
        "img": rng.random((32, 32)).astype(np.float32),
        "label": 1,
        "pred": int(np.argmax(probs)),
        "conf": float(probs.max()),
        "hidden_sizes": [6],
        "dropout_masks": [rng.random(6) < 0.3],
        "dropout_p": 0.3,
        "classes": ["circle", "square", "triangle"],
    }
    if with_train_loss:
        snapshot["train_loss_hist"] = rng.random(epoch).tolist()
    return snapshot


def _write_marker(path):
    """Module-level payload used to prove that loading never unpickles."""
    Path(path).write_text("pickle executed", encoding="utf-8")


class _Exploit:
    """Object whose pickle payload would write a marker file if unpickled."""

    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return (_write_marker, (self.marker,))


def _write_legacy_archive(path, marker):
    legacy_snapshots = np.empty(1, dtype=object)
    legacy_snapshots[0] = _Exploit(marker)
    np.savez(str(path), snapshots=legacy_snapshots)


def test_roundtrip_preserves_snapshots(tmp_path):
    snapshots = [_make_snapshot(e) for e in (1, 2, 3)]
    path = tmp_path / "snapshots.npz"
    save_snapshots(str(path), snapshots)

    loaded = load_snapshots(str(path))
    assert len(loaded) == 3
    for original, restored in zip(snapshots, loaded):
        assert restored["epoch"] == original["epoch"]
        assert restored["label"] == original["label"]
        assert restored["pred"] == original["pred"]
        assert restored["conf"] == pytest.approx(original["conf"], rel=1e-6)
        assert restored["hidden_sizes"] == original["hidden_sizes"]
        assert restored["dropout_p"] == original["dropout_p"]
        assert restored["classes"] == original["classes"]
        assert restored["loss_hist"] == pytest.approx(original["loss_hist"])
        assert restored["acc_hist"] == pytest.approx(original["acc_hist"])
        assert restored["train_loss_hist"] == pytest.approx(original["train_loss_hist"])
        assert len(restored["acts"]) == len(original["acts"])
        for got, want in zip(restored["acts"], original["acts"]):
            np.testing.assert_allclose(got, want)
        assert restored["acts"][0].dtype == np.float32
        for got, want in zip(restored["weights"], original["weights"]):
            np.testing.assert_allclose(got, want)
        np.testing.assert_allclose(restored["img"], original["img"])
        assert len(restored["dropout_masks"]) == len(original["dropout_masks"])
        for got, want in zip(restored["dropout_masks"], original["dropout_masks"]):
            np.testing.assert_array_equal(got, want)
            assert got.dtype == bool


def test_roundtrip_without_train_loss_history(tmp_path):
    path = tmp_path / "snapshots.npz"
    save_snapshots(str(path), [_make_snapshot(1, with_train_loss=False)])
    loaded = load_snapshots(str(path))
    assert len(loaded) == 1
    assert "train_loss_hist" not in loaded[0]


def test_empty_snapshot_list_roundtrips(tmp_path):
    path = tmp_path / "snapshots.npz"
    save_snapshots(str(path), [])
    assert load_snapshots(str(path)) == []


def test_archive_is_pickle_free_and_versioned(tmp_path):
    path = tmp_path / "snapshots.npz"
    save_snapshots(str(path), [_make_snapshot(1), _make_snapshot(2)])

    # Loading with allow_pickle=False must succeed and expose no object arrays.
    with np.load(str(path), allow_pickle=False) as archive:
        keys = list(archive.files)
        assert "snapshots" not in keys
        assert VERSION_KEY in keys
        assert METADATA_KEY in keys
        assert int(archive[VERSION_KEY].reshape(-1)[0]) == FORMAT_VERSION
        for key in keys:
            assert archive[key].dtype.kind != "O", key
        metadata = json.loads(str(archive[METADATA_KEY].item()))

    assert metadata["format"] == FORMAT_NAME
    assert metadata["format_version"] == FORMAT_VERSION
    assert metadata["snapshot_count"] == 2
    assert [record["epoch"] for record in metadata["snapshots"]] == [1, 2]

    # Every archive member is a plain .npy array; nothing is pickled.
    with zipfile.ZipFile(path) as archive_zip:
        assert archive_zip.namelist()
        assert all(name.endswith(".npy") for name in archive_zip.namelist())


@pytest.mark.parametrize("field", ["img", "acts"])
def test_save_rejects_object_arrays_instead_of_pickling(tmp_path, field):
    snapshot = _make_snapshot(1)
    if field == "acts":
        snapshot["acts"][0] = np.array([object()], dtype=object)
    else:
        snapshot["img"] = np.array([[None]], dtype=object)
    path = tmp_path / "bad.npz"
    with pytest.raises(ValueError, match="Object arrays"):
        save_snapshots(str(path), [snapshot])
    assert not path.exists()


def test_save_rejects_missing_required_field(tmp_path):
    snapshot = _make_snapshot(1)
    del snapshot["classes"]
    path = tmp_path / "bad.npz"
    with pytest.raises(ValueError, match="missing required field"):
        save_snapshots(str(path), [snapshot])
    assert not path.exists()


def test_legacy_pickled_archive_is_rejected_without_executing(tmp_path):
    marker = tmp_path / "executed.txt"
    path = tmp_path / "snapshots.npz"
    _write_legacy_archive(path, marker)

    # Confirm the legacy archive really carries a live pickle payload: a
    # function reference that would write the marker if unpickled.
    with zipfile.ZipFile(path) as archive_zip:
        payload = archive_zip.read("snapshots.npy")
    assert b"_write_marker" in payload

    with pytest.raises(SnapshotFormatError, match="legacy pickled") as excinfo:
        load_snapshots(str(path))

    assert "was not deserialized" in str(excinfo.value)
    assert not marker.exists()


def test_raw_pickled_npy_is_rejected_without_executing(tmp_path):
    marker = tmp_path / "executed.txt"
    path = tmp_path / "legacy_snapshots.npz"
    payload = np.empty(1, dtype=object)
    payload[0] = _Exploit(marker)
    with open(path, "wb") as handle:
        np.save(handle, payload, allow_pickle=True)

    with pytest.raises(SnapshotFormatError, match="Could not read"):
        load_snapshots(str(path))
    assert not marker.exists()


def test_unrecognized_or_corrupt_files_raise_format_error(tmp_path):
    garbage = tmp_path / "garbage.npz"
    garbage.write_bytes(b"not a numpy archive")
    with pytest.raises(SnapshotFormatError, match="Could not read"):
        load_snapshots(str(garbage))

    plain = tmp_path / "plain.npz"
    np.savez(str(plain), foo=np.arange(3))
    with pytest.raises(SnapshotFormatError, match="not a recognized"):
        load_snapshots(str(plain))


def test_newer_format_version_is_rejected(tmp_path):
    path = tmp_path / "snapshots.npz"
    save_snapshots(str(path), [_make_snapshot(1)])
    with np.load(str(path), allow_pickle=False) as archive:
        arrays = {key: np.array(archive[key], copy=True) for key in archive.files}
    arrays[VERSION_KEY] = np.array([FORMAT_VERSION + 1], dtype=np.int64)
    future = tmp_path / "future.npz"
    np.savez(str(future), **arrays)

    with pytest.raises(SnapshotFormatError, match="format version"):
        load_snapshots(str(future))


def test_missing_array_is_reported_as_corrupt(tmp_path):
    path = tmp_path / "snapshots.npz"
    save_snapshots(str(path), [_make_snapshot(1)])
    with np.load(str(path), allow_pickle=False) as archive:
        arrays = {
            key: np.array(archive[key], copy=True)
            for key in archive.files
            if key != "s0_img"
        }
    truncated = tmp_path / "truncated.npz"
    np.savez(str(truncated), **arrays)

    with pytest.raises(SnapshotFormatError, match="corrupt or incomplete"):
        load_snapshots(str(truncated))


def test_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_snapshots(str(tmp_path / "does-not-exist.npz"))


def test_visualize_cli_rejects_legacy_pickle_without_traceback(tmp_path):
    marker = tmp_path / "executed.txt"
    path = tmp_path / "snapshots.npz"
    _write_legacy_archive(path, marker)
    output = tmp_path / "out.gif"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.visualize",
            "--input",
            str(path),
            "--output",
            str(output),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 1
    assert "legacy pickled" in result.stderr.lower()
    assert "Traceback" not in result.stderr
    assert not marker.exists()
    assert not output.exists()
