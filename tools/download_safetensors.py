#!/usr/bin/env python3
"""Resumable multi-threaded chunked downloader for HuggingFace safetensors."""
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CHUNK_SIZE = 32 * 1024 * 1024  # 32 MiB
MAX_WORKERS = 4

def download_chunk(url: str, dest_path: Path, start: int, end: int, part_id: int):
    # Retry loop
    for attempt in range(5):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "Mozilla/5.0 (Macintosh; Apple Silicon)"
                }
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
                expected = end - start + 1
                if len(data) != expected:
                    raise IOError(f"Truncated chunk: got {len(data)}, expected {expected}")
                with open(dest_path, "r+b") as f:
                    f.seek(start)
                    f.write(data)
            return part_id, len(data)
        except Exception as e:
            if attempt == 4:
                raise
            time.sleep(1 + attempt * 2)

def main():
    if len(sys.argv) < 3:
        print("Usage: download_safetensors.py <url> <dest_path>")
        sys.exit(1)

    url = sys.argv[1]
    dest_path = Path(sys.argv[2])
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    state_file = dest_path.with_suffix(dest_path.suffix + ".state")

    # Get total file size via HEAD or range 0-0
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        cr = resp.headers.get("Content-Range")
        if cr:
            total_size = int(cr.split("/")[-1])
        else:
            total_size = int(resp.headers.get("Content-Length"))

    print(f"Total size: {total_size} bytes ({total_size / (1024**3):.2f} GiB)")

    # Pre-allocate sparse or zero file if not exists
    if not dest_path.exists() or dest_path.stat().st_size != total_size:
        print("Initializing destination file...")
        with open(dest_path, "wb") as f:
            f.truncate(total_size)
        finished_chunks = set()
    else:
        # Load state if exists
        if state_file.exists():
            finished_chunks = set(int(x.strip()) for x in state_file.read_text().split() if x.strip())
            print(f"Resuming: {len(finished_chunks)} chunks already finished.")
        else:
            finished_chunks = set()

    # Calculate chunks
    chunks = []
    chunk_idx = 0
    pos = 0
    while pos < total_size:
        end = min(pos + CHUNK_SIZE - 1, total_size - 1)
        if chunk_idx not in finished_chunks:
            chunks.append((chunk_idx, pos, end))
        pos = end + 1
        chunk_idx += 1

    total_chunks = chunk_idx
    print(f"Total chunks: {total_chunks}, Pending: {len(chunks)}")

    if not chunks:
        print("Download already complete.")
        return

    bytes_downloaded = len(finished_chunks) * CHUNK_SIZE
    t0 = time.time()
    last_log = t0
    completed_in_session = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(download_chunk, url, dest_path, start, end, idx): idx
            for idx, start, end in chunks
        }
        for future in as_completed(futures):
            idx, nbytes = future.result()
            finished_chunks.add(idx)
            bytes_downloaded += nbytes
            completed_in_session += nbytes

            # Save state
            with open(state_file, "a") as f:
                f.write(f"{idx}\n")

            now = time.time()
            if now - last_log >= 10:  # log every 10s
                elapsed = now - t0
                speed_mb = (completed_in_session / (1024 * 1024)) / elapsed if elapsed > 0 else 0
                pct = (len(finished_chunks) / total_chunks) * 100
                print(f"Progress: {len(finished_chunks)}/{total_chunks} ({pct:.1f}%) | "
                      f"{bytes_downloaded / (1024**3):.2f}/{total_size / (1024**3):.2f} GiB | "
                      f"{speed_mb:.1f} MB/s")
                last_log = now

    print(f"Download complete: {dest_path}")
    if state_file.exists():
        state_file.unlink()

if __name__ == "__main__":
    main()
