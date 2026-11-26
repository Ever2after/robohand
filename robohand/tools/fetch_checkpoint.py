"""Fetch an authorized HF checkpoint using bounded resumable HTTP ranges."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import hashlib
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen


def fetch(repo, filename, output, workers=8, revision=None):
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    metadata = get_hf_file_metadata(hf_hub_url(repo, filename, revision=revision), token=True)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    expected = metadata.etag.strip('"')

    def valid():
        if not output.is_file() or output.stat().st_size != metadata.size:
            return False
        if len(expected) == 64:
            with output.open('rb') as f:
                digest = hashlib.file_digest(f, 'sha256').hexdigest()
            return digest == expected
        return True

    if valid():
        return output
    parts = output.with_name(output.name+'.parts')
    parts.mkdir(exist_ok=True)
    chunks = [(start, min(start+8*1024*1024, metadata.size)-1)
              for start in range(0, metadata.size, 8*1024*1024)]

    def transfer(bounds):
        start, end = bounds
        piece = parts/str(start)
        if piece.is_file() and piece.stat().st_size == end-start+1:
            return piece
        for attempt in range(4):
            try:
                # This is an HF-provided signed CDN URL. Never forward the HF token.
                request = Request(metadata.location, headers={'Range': f'bytes={start}-{end}'})
                with urlopen(request, timeout=30) as response:
                    if response.status != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {start}-'):
                        raise OSError('Unexpected checkpoint range response')
                    data = response.read()
                if len(data) != end-start+1:
                    raise OSError('Truncated checkpoint range')
                temporary = piece.with_suffix('.tmp')
                temporary.write_bytes(data)
                temporary.replace(piece)
                return piece
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(attempt+1)

    print(f'{repo}/{filename}: {metadata.size/2**30:.2f} GiB', flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(transfer, item) for item in chunks]
        for i, job in enumerate(as_completed(jobs), 1):
            job.result()
            if i % 25 == 0:
                print(f'Checkpoint ranges {i}/{len(jobs)}', flush=True)
    temporary = output.with_name(output.name+'.download')
    with temporary.open('wb') as target:
        for start, _ in chunks:
            with (parts/str(start)).open('rb') as source:
                shutil.copyfileobj(source, target)
    temporary.replace(output)
    if not valid():
        output.unlink()
        raise RuntimeError('Checkpoint SHA256 mismatch')
    shutil.rmtree(parts)
    print(f'Verified checkpoint: {output}', flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo')
    parser.add_argument('filename')
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--revision')
    args = parser.parse_args()
    fetch(args.repo, args.filename, args.output, args.workers, args.revision)


if __name__ == '__main__':
    main()
