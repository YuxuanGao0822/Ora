"""Stage only the public evaluation shards. Run from the Amax runtime root."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import pyarrow.parquet as pq

sources = json.loads(Path(__file__).with_name("sources.json").read_text())
data = Path("data/lmms-a5a61e6")
endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
if endpoint not in {"https://huggingface.co", "https://hf-mirror.com"}:
    raise ValueError("Expected the public HF Hub or the approved mirror")


def path(task, i):
    if task == "erqa":
        return Path("data/erqa.parquet")
    return data / f"{task}-{i:02d}.parquet"


def verify(filename, shard):
    if filename.stat().st_size != shard["size"]:
        raise ValueError(f"Size mismatch {filename}")
    with filename.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != shard["sha256"]:
            raise ValueError(f"SHA-256 mismatch {filename}")
    return pq.ParquetFile(filename).metadata.num_rows


def download(task, i, shard):
    dest = path(task, i)
    if dest.exists():
        return verify(dest, shard)
    if shutil.disk_usage(data).free < 2 * shard["size"]:
        raise RuntimeError("Check input paths or available disk")
    ds = sources[task]
    for attempt in range(4):
        repo = ds["repo"]
        if task == "real" and attempt % 2:
            repo = "lmms-lab-encoder/RealWorldQA"
        url = f"{endpoint}/datasets/{repo}/resolve/{ds['revision']}/{shard['file']}"
        with tempfile.NamedTemporaryFile(dir=data, prefix=dest.stem + "-") as temp:
            args = ["curl", "-q", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
                    "--connect-timeout", "12", "--max-time", "480", "--speed-limit", "4096",
                    "--speed-time", "35", "--max-filesize", str(shard["size"]),
                    "--output", temp.name, "-w", "%{http_code}", url]
            r = subprocess.run(args, capture_output=True)
            if r.returncode == 0:
                count = verify(Path(temp.name), shard)
                os.link(temp.name, dest)
                print("verified", dest, count, shard["size"], flush=True)
                return count
            print("retry", dest, r.returncode, r.stdout.decode(), flush=True)
        time.sleep(4 + 5 * attempt)
    raise RuntimeError(f"Network error for {dest}")


def fetch(task):
    ds = sources[task]
    n = sum(download(task, i, shard) for i, shard in enumerate(ds["files"]))
    if n != ds["rows"]:
        raise ValueError(f"{task} expected {ds['rows']} rows, got {n}")
    print("ready", task, n, time.strftime("%T"), flush=True)


if __name__ == "__main__":
    assert __debug__ and sys.platform == "linux" and os.geteuid() != 0
    os.umask(0o077)
    data.mkdir(exist_ok=True, parents=True)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(fetch, t) for t in (sys.argv[1:] or sources.keys())]
        failed = []
        for j in concurrent.futures.as_completed(jobs):
            if j.exception():
                failed.append(str(j.exception()))
    if failed:
        raise SystemExit(str(failed))
