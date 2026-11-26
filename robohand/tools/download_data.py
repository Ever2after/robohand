"""Download a revision of the public RGB-D dataset into ROBOHAND_DATA."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from fnmatch import fnmatchcase
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

from ..paths import DATA_ROOT

REPO_ID = "Ever2after/robohand-data"


def verify_file(path, item):
    if not path.is_file() or path.stat().st_size != item.size:
        return False
    lfs = getattr(item, 'lfs', None)
    if lfs is None:
        return True
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest() == lfs.sha256


def download_http(item, revision, output):
    """Resumable HTTP transport for servers where Xet/CAS is slow/unavailable."""
    path = output / item.rfilename
    if verify_file(path, item):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".download")
    url = (f"https://huggingface.co/datasets/{REPO_ID}/resolve/{revision}/"
           f"{quote(item.rfilename)}?download=true")
    for attempt in range(4):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > item.size or (offset == item.size and partial.exists() and not verify_file(partial, item)):
                partial.unlink()
                offset = 0
            while offset < item.size or not partial.exists():
                # Bounded ranges avoid long stalls on large CDN responses.
                ranged = item.size > 8 * 1024 * 1024
                end = min(offset + 8 * 1024 * 1024, item.size)-1
                headers = {"Range": f"bytes={offset}-{end}"} if ranged else {}
                with urlopen(Request(url, headers=headers), timeout=30) as response:
                    append = offset > 0 and response.status == 206
                    if response.status == 206 and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise OSError("Invalid resumed Content-Range")
                    with partial.open("ab" if append else "wb") as target:
                        for chunk in iter(lambda: response.read(1024 * 1024), b""):
                            target.write(chunk)
                new_offset = partial.stat().st_size
                if new_offset == offset and item.size:
                    raise OSError("HTTP download made no progress")
                offset = new_offset
            if not verify_file(partial, item):
                raise OSError(f"Incomplete or corrupt HTTP download: {item.rfilename}")
            partial.replace(path)
            return
        except OSError:
            if attempt == 3:
                raise
            time.sleep(attempt+1)


def main():
    from huggingface_hub import HfApi, snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA_ROOT)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--transport", choices=("http", "hub"), default="http")
    parser.add_argument("--include", action="append", default=[], metavar="GLOB",
                        help="download matching repository paths only; repeat for additional patterns")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    api = HfApi()
    info = api.dataset_info(REPO_ID, revision=args.revision, files_metadata=True)
    files = [item for item in info.siblings if not args.include or
             any(fnmatchcase(item.rfilename, pattern) for pattern in args.include)]
    if not files:
        parser.error("No dataset files match --include")
    print(f"{REPO_ID}@{info.sha}: {len(files)} files, "
          f"{sum(f.size or 0 for f in files) / 2**30:.2f} GiB", flush=True)
    if args.transport == "hub":
        snapshot_download(REPO_ID, repo_type="dataset", revision=info.sha,
                          local_dir=args.output, max_workers=args.workers, allow_patterns=args.include or None)
        for item in files:
            if not verify_file(args.output / item.rfilename, item):
                raise RuntimeError(f'Missing or corrupt download: {item.rfilename}')
    else:
        # Small manifests/calibrations first, then recordings, then calibration captures.
        files = sorted(files, key=lambda f: (0 if f.rfilename.endswith(".json") else
                       1 if f.rfilename.startswith("recordings/") else 2, f.rfilename))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(download_http, item, info.sha, args.output) for item in files]
            for i, job in enumerate(as_completed(jobs), 1):
                job.result()
                if i % 20 == 0:
                    print(f"Downloaded/available {i}/{len(files)} files", flush=True)
    manifest = args.output / 'download_manifest.json'
    temporary = manifest.with_suffix('.tmp')
    temporary.write_text(json.dumps({
        "repo_id": REPO_ID, "revision": info.sha, "verified_files": len(files),
        "bytes": sum(f.size or 0 for f in files), "include": args.include,
    }, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest)
    print(f"Verified {len(files)} files in {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
