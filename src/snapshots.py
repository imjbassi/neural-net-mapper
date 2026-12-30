"""Safe, versioned snapshot serialization for neural-net-mapper.

Training snapshots used to be stored as a pickled object array inside
``snapshots.npz``. Reading such a file with ``allow_pickle=True`` executes
arbitrary Python embedded in it, so a downloaded or swapped snapshot file
could run code on the machine that renders it.

The format implemented here (version 2) is pickle-free:

* Numeric arrays -- activations, weights, per-epoch losses/accuracy, the input
  image and dropout masks -- are stored as ordinary NumPy arrays in an NPZ
  archive.
* Structural and scalar metadata -- epochs, labels, predictions, class names,
  layer sizes, array counts -- is stored as a JSON document under the
  ``metadata_json`` key.
* A ``format_version`` marker identifies the format.

The archive is always read with ``np.load(path, allow_pickle=False)``. A file
from the old pickled format is detected by its ``snapshots`` array key and
rejected with a clear error *without* being deserialized.
"""

from __future__ import annotations

import json
import os
import zipfile
from collections.abc import Mapping
from typing import Any, Dict, List, Optional

import numpy as np

FORMAT_NAME = "neural-net-mapper.snapshots"
FORMAT_VERSION = 2

#: Key of the integer format marker stored in the NPZ archive.
VERSION_KEY = "format_version"
#: Key of the JSON metadata document stored in the NPZ archive.
METADATA_KEY = "metadata_json"
#: Key used by the legacy pickled format:
#: ``np.savez(path, snapshots=np.array(snapshots, dtype=object))``.
LEGACY_KEY = "snapshots"

_REQUIRED_KEYS = (
    "epoch",
    "acts",
    "weights",
    "loss_hist",
    "acc_hist",
    "img",
    "label",
    "pred",
    "conf",
    "hidden_sizes",
    "dropout_masks",
    "dropout_p",
    "classes",
)
_NUMERIC_KINDS = "biuf"


class SnapshotFormatError(ValueError):
    """Raised when a snapshot archive is legacy, malformed, or unsupported."""


def _array_key(index: int, field: str, position: Optional[int] = None) -> str:
    key = f"s{index}_{field}"
    if position is not None:
        key = f"{key}_{position}"
    return key


def _require_numeric(value: Any, field: str, index: int) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in _NUMERIC_KINDS:
        raise ValueError(
            f"Snapshot {index}: field {field!r} must contain numeric or boolean data, "
            f"got dtype {array.dtype}. Object arrays (pickle) cannot be saved."
        )
    return array


def _require_int(value: Any, field: str, index: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Snapshot {index}: field {field!r} must be an integer") from exc


def _require_float(value: Any, field: str, index: int) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Snapshot {index}: field {field!r} must be a number") from exc


def _require_int_list(value: Any, field: str, index: int) -> List[int]:
    try:
        return [int(v) for v in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Snapshot {index}: field {field!r} must be a sequence of integers"
        ) from exc


def save_snapshots(path: str, snapshots: Any) -> None:
    """Write snapshots in the safe, versioned, pickle-free format.

    Args:
        path: Destination ``.npz`` path.
        snapshots: Sequence of snapshot dicts as produced by ``train_model``.

    Raises:
        TypeError: If ``snapshots`` is not a sequence of mappings.
        ValueError: If a snapshot is missing a required field or contains a
            non-numeric array that would require pickle.
    """
    try:
        snapshot_list = list(snapshots)
    except TypeError as exc:
        raise TypeError("snapshots must be a sequence of snapshot dictionaries") from exc

    arrays: Dict[str, np.ndarray] = {}
    records: List[Dict[str, Any]] = []

    for index, snapshot in enumerate(snapshot_list):
        if not isinstance(snapshot, Mapping):
            raise TypeError(
                f"Snapshot {index} must be a mapping, got {type(snapshot).__name__}"
            )
        missing = [key for key in _REQUIRED_KEYS if key not in snapshot]
        if missing:
            raise ValueError(
                f"Snapshot {index} is missing required field(s): {', '.join(missing)}"
            )

        acts = list(snapshot["acts"])
        weights = list(snapshot["weights"])
        dropout_masks = list(snapshot["dropout_masks"])

        for position, value in enumerate(acts):
            arrays[_array_key(index, "acts", position)] = _require_numeric(value, "acts", index)
        for position, value in enumerate(weights):
            arrays[_array_key(index, "weights", position)] = _require_numeric(
                value, "weights", index
            )
        for position, value in enumerate(dropout_masks):
            mask = _require_numeric(value, "dropout_masks", index)
            arrays[_array_key(index, "dropout_masks", position)] = mask.astype(bool)

        arrays[_array_key(index, "img")] = _require_numeric(snapshot["img"], "img", index)
        arrays[_array_key(index, "loss_hist")] = (
            _require_numeric(snapshot["loss_hist"], "loss_hist", index)
            .astype(np.float64, copy=False)
            .reshape(-1)
        )
        arrays[_array_key(index, "acc_hist")] = (
            _require_numeric(snapshot["acc_hist"], "acc_hist", index)
            .astype(np.float64, copy=False)
            .reshape(-1)
        )

        has_train_loss = (
            "train_loss_hist" in snapshot and snapshot["train_loss_hist"] is not None
        )
        if has_train_loss:
            arrays[_array_key(index, "train_loss_hist")] = (
                _require_numeric(snapshot["train_loss_hist"], "train_loss_hist", index)
                .astype(np.float64, copy=False)
                .reshape(-1)
            )

        classes = [str(c) for c in snapshot["classes"]]
        records.append(
            {
                "epoch": _require_int(snapshot["epoch"], "epoch", index),
                "label": _require_int(snapshot["label"], "label", index),
                "pred": _require_int(snapshot["pred"], "pred", index),
                "conf": _require_float(snapshot["conf"], "conf", index),
                "hidden_sizes": _require_int_list(
                    snapshot["hidden_sizes"], "hidden_sizes", index
                ),
                "dropout_p": _require_float(snapshot["dropout_p"], "dropout_p", index),
                "classes": classes,
                "n_acts": len(acts),
                "n_weights": len(weights),
                "has_train_loss_hist": has_train_loss,
                "n_dropout_masks": len(dropout_masks),
            }
        )

    metadata = {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "snapshot_count": len(snapshot_list),
        "snapshots": records,
    }
    arrays[VERSION_KEY] = np.array([FORMAT_VERSION], dtype=np.int64)
    arrays[METADATA_KEY] = np.array(json.dumps(metadata, sort_keys=True))

    # np.savez only pickles object arrays; every array above is validated to be
    # numeric/bool or a plain unicode string, so no pickle payload is written.
    np.savez(path, **arrays)


def _legacy_error(path: str) -> SnapshotFormatError:
    return SnapshotFormatError(
        f"Refusing to load {path!r}: it uses the legacy pickled snapshot format "
        f"(an object array stored under the {LEGACY_KEY!r} key). Pickle can execute "
        "arbitrary code, so the file was not deserialized. Re-run training with the "
        "current version (for example `python -m src.main`) to regenerate snapshots "
        "in the safe format, then retry."
    )


def _unreadable_error(path: str, exc: BaseException) -> SnapshotFormatError:
    return SnapshotFormatError(
        f"Could not read {path!r} as a safe snapshot archive: {exc}. The file may be "
        "a legacy pickled snapshot, a truncated download, or not an NPZ file. No "
        "pickle data was loaded. Regenerate snapshots with the current version and retry."
    )


def _rebuild_snapshots(
    data: Any, metadata: Any, path: str
) -> List[Dict[str, Any]]:
    if not isinstance(metadata, dict) or metadata.get("format") != FORMAT_NAME:
        found = metadata.get("format") if isinstance(metadata, dict) else type(metadata).__name__
        raise SnapshotFormatError(
            f"{path!r} has unrecognized snapshot metadata (format {found!r}); "
            "legacy pickled snapshot files are not loaded. Regenerate snapshots by "
            "re-running training."
        )
    meta_version = metadata.get("format_version")
    if meta_version != FORMAT_VERSION:
        raise SnapshotFormatError(
            f"{path!r} metadata declares snapshot format version {meta_version!r}, "
            f"but this version of neural-net-mapper reads version {FORMAT_VERSION}."
        )
    records = metadata.get("snapshots")
    if not isinstance(records, list):
        raise SnapshotFormatError(f"{path!r} metadata has no snapshot list")
    if metadata.get("snapshot_count") != len(records):
        raise SnapshotFormatError(
            f"{path!r} metadata snapshot_count does not match its snapshot records"
        )

    snapshots: List[Dict[str, Any]] = []
    try:
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise SnapshotFormatError(
                    f"{path!r} metadata for snapshot {index} is not an object"
                )
            n_acts = int(record["n_acts"])
            n_weights = int(record["n_weights"])
            n_dropout_masks = int(record["n_dropout_masks"])
            snapshot: Dict[str, Any] = {
                "epoch": int(record["epoch"]),
                "acts": [
                    np.array(data[_array_key(index, "acts", j)], copy=True)
                    for j in range(n_acts)
                ],
                "weights": [
                    np.array(data[_array_key(index, "weights", j)], copy=True)
                    for j in range(n_weights)
                ],
                "loss_hist": [
                    float(v)
                    for v in np.asarray(data[_array_key(index, "loss_hist")]).reshape(-1)
                ],
                "acc_hist": [
                    float(v)
                    for v in np.asarray(data[_array_key(index, "acc_hist")]).reshape(-1)
                ],
                "img": np.array(data[_array_key(index, "img")], copy=True),
                "label": int(record["label"]),
                "pred": int(record["pred"]),
                "conf": float(record["conf"]),
                "hidden_sizes": [int(v) for v in record["hidden_sizes"]],
                "dropout_masks": [
                    np.array(data[_array_key(index, "dropout_masks", j)], dtype=bool, copy=True)
                    for j in range(n_dropout_masks)
                ],
                "dropout_p": float(record["dropout_p"]),
                "classes": [str(c) for c in record["classes"]],
            }
            if record.get("has_train_loss_hist"):
                snapshot["train_loss_hist"] = [
                    float(v)
                    for v in np.asarray(
                        data[_array_key(index, "train_loss_hist")]
                    ).reshape(-1)
                ]
            snapshots.append(snapshot)
    except SnapshotFormatError:
        raise
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise SnapshotFormatError(
            f"{path!r} is corrupt or incomplete: {type(exc).__name__}: {exc}. "
            "Regenerate the snapshots with the current version."
        ) from exc
    return snapshots


def load_snapshots(path: str = "outputs/snapshots.npz") -> List[Dict[str, Any]]:
    """Load snapshots from a safe-format archive.

    The archive is read with ``np.load(..., allow_pickle=False)``; no pickle
    payload is ever deserialized.

    Args:
        path: Path to ``snapshots.npz`` written by :func:`save_snapshots`.

    Returns:
        List of snapshot dictionaries with the same fields that training saved.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        SnapshotFormatError: If the file is a legacy pickled archive, malformed,
            or of an unsupported format version.
    """
    path = os.fspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Snapshot file not found: {path}")

    try:
        with np.load(path, allow_pickle=False) as data:
            files = list(data.files)
            # Detect the legacy pickled archive *before* touching its arrays:
            # reading the old "snapshots" entry would require unpickling.
            if LEGACY_KEY in files and VERSION_KEY not in files:
                raise _legacy_error(path)
            if VERSION_KEY not in files or METADATA_KEY not in files:
                raise SnapshotFormatError(
                    f"{path!r} is not a recognized neural-net-mapper snapshot archive "
                    f"(expected keys {VERSION_KEY!r} and {METADATA_KEY!r}; found "
                    f"{sorted(files)}). Legacy pickled snapshot files are not loaded; "
                    "regenerate snapshots by re-running training."
                )

            version_array = np.asarray(data[VERSION_KEY])
            if version_array.size != 1 or version_array.dtype.kind not in "iu":
                raise SnapshotFormatError(
                    f"{path!r} has a corrupt snapshot format version marker"
                )
            version = int(version_array.reshape(-1)[0])
            if version != FORMAT_VERSION:
                raise SnapshotFormatError(
                    f"{path!r} uses snapshot format version {version}, but this version "
                    f"of neural-net-mapper reads format version {FORMAT_VERSION}. "
                    "Upgrade neural-net-mapper or regenerate the snapshots with this version."
                )

            try:
                metadata = json.loads(str(data[METADATA_KEY].item()))
            except (AttributeError, TypeError, ValueError) as exc:
                raise SnapshotFormatError(
                    f"{path!r} has corrupt JSON metadata: {exc}"
                ) from exc

            return _rebuild_snapshots(data, metadata, path)
    except SnapshotFormatError:
        raise
    except FileNotFoundError:
        raise
    except (ValueError, OSError, EOFError, zipfile.BadZipFile, KeyError) as exc:
        raise _unreadable_error(path, exc) from exc
