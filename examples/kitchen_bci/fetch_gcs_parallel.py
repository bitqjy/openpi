"""Parallel ranged download of a public GCS prefix into the openpi cache layout.

The A800 reaches storage.googleapis.com at only ~0.3 MB/s per connection, so
openpi's single-stream download of pi05_base (12.4 GB) takes many hours. This
fetches all objects of the prefix with many concurrent Range requests, verifies
every object's MD5 (or CRC32C for composite objects) against GCS metadata, and only then renames the result to the
path openpi's ``download.maybe_download`` uses (which then needs no network).

Usage:
    python examples/kitchen_bci/fetch_gcs_parallel.py --prefix checkpoints/pi05_base/params
"""

import base64
import concurrent.futures
import dataclasses
import hashlib
import json
import os
import pathlib
import shutil
import time
import urllib.parse
import urllib.request

import tyro


@dataclasses.dataclass
class Args:
    prefix: str = "checkpoints/pi05_base/params"
    bucket: str = "openpi-assets"
    cache: pathlib.Path = pathlib.Path(os.environ.get("OPENPI_DATA_HOME", "~/.cache/openpi")).expanduser()
    connections: int = 48
    chunk_mb: int = 8


def list_objects(bucket: str, prefix: str) -> list[dict]:
    items, token = [], None
    while True:
        query = {"prefix": prefix.rstrip("/") + "/", "fields": "items(name,size,md5Hash,crc32c),nextPageToken"}
        if token:
            query["pageToken"] = token
        url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?" + urllib.parse.urlencode(query)
        with urllib.request.urlopen(url, timeout=60) as response:
            page = json.load(response)
        items += [i for i in page.get("items", []) if not i["name"].endswith("/")]
        token = page.get("nextPageToken")
        if not token:
            return items


def fetch(bucket: str, name: str, start: int, end: int, path: pathlib.Path) -> int:
    url = f"https://storage.googleapis.com/{bucket}/{urllib.parse.quote(name)}"
    for attempt in range(20):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(request, timeout=120) as response:
                data = response.read()
            if len(data) != end - start + 1:
                raise OSError("short read")
            with path.open("r+b") as stream:
                stream.seek(start)
                stream.write(data)
            return len(data)
        except OSError:
            time.sleep(min(30, 2**attempt))
    raise RuntimeError(f"failed {name} {start}-{end}")


def checksum_ok(path: pathlib.Path, item: dict) -> bool:
    """MD5 when GCS has one; composite (parallel-uploaded) objects only carry CRC32C."""
    if "md5Hash" in item:
        digest = hashlib.md5()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 24), b""):
                digest.update(block)
        return base64.b64encode(digest.digest()).decode() == item["md5Hash"]
    import google_crc32c

    checksum = google_crc32c.Checksum()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            checksum.update(block)
    return base64.b64encode(checksum.digest()).decode() == item["crc32c"]


def main(args: Args) -> None:
    final = (args.cache / args.bucket / args.prefix).resolve()
    if final.exists():
        print(f"{final} already exists")
        return
    staging = final.with_name(final.name + ".parallel")
    done_file = staging / ".done_chunks.json"
    items = list_objects(args.bucket, args.prefix)
    total = sum(int(i["size"]) for i in items)
    print(json.dumps({"objects": len(items), "gigabytes": round(total / 1e9, 2)}), flush=True)
    staging.mkdir(parents=True, exist_ok=True)
    done = set(json.loads(done_file.read_text())) if done_file.exists() else set()
    chunk = args.chunk_mb << 20
    jobs = []
    for item in items:
        path = staging / item["name"][len(args.prefix.rstrip("/")) + 1 :]
        path.parent.mkdir(parents=True, exist_ok=True)
        size = int(item["size"])
        if not path.exists() or path.stat().st_size != size:
            with path.open("wb") as stream:
                stream.truncate(size)
        for start in range(0, size, chunk):
            key = f"{item['name']}:{start}"
            if key not in done:
                jobs.append((key, item["name"], start, min(size, start + chunk) - 1, path))
    fetched, began = sum(int(i["size"]) for i in items) - sum(j[3] - j[2] + 1 for j in jobs), time.time()
    with concurrent.futures.ThreadPoolExecutor(args.connections) as pool:
        futures = {pool.submit(fetch, args.bucket, n, s, e, p): k for k, n, s, e, p in jobs}
        for count, future in enumerate(concurrent.futures.as_completed(futures), 1):
            fetched += future.result()
            done.add(futures[future])
            if count % 20 == 0 or count == len(futures):
                done_file.write_text(json.dumps(sorted(done)))
                rate = (fetched - (total - sum(j[3] - j[2] + 1 for j in jobs))) / max(1e-6, time.time() - began)
                print(json.dumps({"gigabytes": round(fetched / 1e9, 2), "of": round(total / 1e9, 2),
                                  "MBps": round(rate / 1e6, 2)}), flush=True)
    for item in items:
        path = staging / item["name"][len(args.prefix.rstrip("/")) + 1 :]
        if not checksum_ok(path, item):
            raise RuntimeError(f"Checksum mismatch for {item['name']}")
    done_file.unlink()
    shutil.move(staging, final)
    print(json.dumps({"verified": len(items), "path": str(final)}), flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
