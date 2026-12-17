"""Check a pre-staged BF16 model and pinned evaluator against public file identities."""
import hashlib
import json
from pathlib import Path


def verify():
    manifest = json.loads(Path(__file__).with_name("model.json").read_text())
    folder = Path("models/bf16-88b95839")
    for file in manifest["files"]:
        p = folder / file["name"]
        n = p.stat().st_size
        if n != file["size"]:
            raise ValueError(f"Size mismatch for {p}")
        if "sha256" in file:
            with p.open("rb") as stream:
                valid = hashlib.file_digest(stream, "sha256").hexdigest() == file["sha256"]
        else:
            valid = hashlib.sha1(f"blob {n}\0".encode() + p.read_bytes()).hexdigest() == file["blob"]
        if not valid:
            raise ValueError(f"Hash mismatch for {p}")
    expected = "c38447cf7927bc9e9498692a544d98bf50a3cdd4c7d09adca5793eb748a9739d"
    if hashlib.sha256(Path("bin/mcq_extract.py").read_bytes()).hexdigest() != expected:
        raise ValueError("Incorrect lmms-eval extractor")
    print("Verified", manifest["model"], manifest["revision"], "and MCQ extractor")


if __name__ == "__main__":
    verify()
