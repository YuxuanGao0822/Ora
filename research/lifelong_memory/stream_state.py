"""Single-writer episode journal. Only committed episodes advance a stream."""

import fcntl
import json
import os
import tempfile
from pathlib import Path


def _line(value: dict) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n"


def _publish(path: Path, text: str) -> None:
    """Link complete files into place once, accepting only exact replays."""
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8") as tmp:
        tmp.write(text)
        tmp.flush()
        os.fchmod(tmp.fileno(), 0o400)
        os.fsync(tmp.fileno())
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            if path.read_text(encoding="utf-8") != text:
                raise ValueError(f"Conflicting immutable record: {path}") from None


class StreamState:
    """Keep the shared manifest separate from method-specific results and external values."""

    def __init__(self, root: Path, method: str, stream: str, manifest: list[dict]):
        root = Path(root).absolute()
        if any(Path(key).parts != (key,) or key == ".." for key in (method, stream)):
            raise ValueError("Method and stream must be single directory names")
        if any(row["stream"] != stream or row["index"] != i for i, row in enumerate(manifest)):
            raise ValueError("Manifest must contain one ordered stream")
        self.manifest_path = root / "manifests" / f"{stream}.jsonl"
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        _publish(self.manifest_path, "".join(map(_line, manifest)))
        self.path = root / method / stream
        self.path.mkdir(parents=True, exist_ok=True)
        self._size = len(manifest)
        self._attempt = self._lock = None

    @property
    def commits(self) -> list[dict]:
        records = []
        for i, path in enumerate(sorted(self.path.glob("*/commit.json"))):
            record = json.loads(path.read_bytes())
            if path.parent.name != f"{i:06d}" or record["index"] != i or i >= self._size:
                raise ValueError(f"Non-contiguous episode journal at {path}")
            if not (path.parent / record["attempt"]).is_dir():
                raise ValueError(f"Missing committed attempt at {path}")
            records.append(record)
        return records

    @property
    def next_index(self) -> int:
        return len(self.commits)

    @property
    def external(self) -> dict:
        """Read only the last explicit snapshot. Never merge evaluation metadata into it."""
        records = self.commits
        return records[-1]["external"] if records else {}

    def begin(self, index: int) -> Path:
        """Acquire this method/stream and create a fresh directory, preserving failed attempts."""
        if self._lock is None:
            lock = (self.path / ".lock").open("a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                lock.close()
                raise
            self._lock = lock
        try:
            if index != self.next_index or index >= self._size:
                raise ValueError(f"Episode {index} is not the next pending episode")
            directory = self.path / f"{index:06d}"
            directory.mkdir(exist_ok=True)
            self._attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=directory))
            return self._attempt
        except Exception:
            self.close()
            raise

    def commit(self, index: int, attempt: Path, summary: dict, external: dict) -> None:
        """Publish the outcome and snapshot together, including genuine task failures."""
        path = self.path / f"{index:06d}" / "commit.json"
        if attempt.parent != path.parent or not attempt.is_dir() or (attempt != self._attempt and not path.exists()):
            raise ValueError(f"Attempt does not own episode {index}")
        record = dict(index=index, attempt=attempt.name, summary=summary, external=external)
        _publish(path, _line(record))
        if attempt == self._attempt:
            self.close()

    def close(self) -> None:
        """Release an unfinished attempt without publishing it. Process exit also releases the lock."""
        if self._lock is not None:
            self._lock.close()
            self._lock = self._attempt = None
