#!/usr/bin/env python3
"""Build one GitHub Pages shard from verified ranges of public raw files.

No emulator or Android process runs here. The input index is the same
pages-chunk-assets index consumed by the browser runtime. Source-map JSON
maps each virtual file path to a public HTTP(S) URL of that file's raw bytes.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import html
import http.client
import json
import os
from pathlib import Path, PurePosixPath
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


class BuildError(RuntimeError):
    pass


class RetryableDownload(BuildError):
    pass


HASH = re.compile(r"^[a-f0-9]{64}$")
CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")


def source_url(value: object) -> str:
    if not isinstance(value, str):
        raise BuildError("Every source-map value must be a public HTTP(S) URL")
    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise BuildError(f"Unsupported source URL: {value}")
    if parsed.username is not None or parsed.password is not None:
        raise BuildError("Source URLs must not contain credentials")
    return value


def safe_path(value: object) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise BuildError(f"Invalid object path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in (".", "..") for part in path.parts):
        raise BuildError(f"Unsafe object path: {value!r}")
    return str(path)


def plan_shard(index: dict, sources: dict, shard: int) -> list[dict]:
    if index.get("format") != "pages-chunk-assets" or index.get("version") != 1:
        raise BuildError("Unsupported asset index")
    if not isinstance(index.get("shards"), list) or not 0 <= shard < len(index["shards"]):
        raise BuildError(f"Shard {shard} is outside the index")
    if not isinstance(index.get("files"), dict) or not isinstance(index.get("objects"), dict):
        raise BuildError("Index requires files and objects dictionaries")
    first = {}
    for virtual, file in index["files"].items():
        size = file.get("size")
        chunk_size = file.get("chunkSize")
        chunks = file.get("chunks")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise BuildError(f"Invalid file size: {virtual}")
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
            raise BuildError(f"Invalid chunk size: {virtual}")
        if not isinstance(chunks, list) or len(chunks) != (size + chunk_size - 1) // chunk_size:
            raise BuildError(f"Invalid chunk count: {virtual}")
        for number, object_id in enumerate(chunks):
            if object_id is None:
                continue  # Zero chunks have no download or stored object.
            if not isinstance(object_id, str) or not HASH.fullmatch(object_id):
                raise BuildError(f"Invalid object hash in {virtual}")
            if object_id not in index["objects"]:
                raise BuildError(f"Missing object {object_id}")
            start = number * chunk_size
            length = min(chunk_size, size - start)
            if index["objects"][object_id].get("size") != length:
                raise BuildError(f"Object size disagrees with file range: {object_id}")
            first.setdefault(object_id, {"virtual": virtual, "start": start, "size": length, "total": size})
    plan = []
    used_paths = set()
    for object_id, obj in index["objects"].items():
        if obj.get("shard") != shard:
            continue
        if object_id not in first:
            raise BuildError(f"Shard has an unreferenced object: {object_id}")
        item = {**first[object_id], "id": object_id, "path": safe_path(obj.get("path")), "encoding": obj.get("encoding"), "expectedStoredSize": obj.get("storedSize")}
        if item["encoding"] not in ("gzip", "identity"):
            raise BuildError(f"Unsupported object encoding: {object_id}")
        if item["path"] in used_paths:
            raise BuildError(f"Two objects share an output path: {item['path']}")
        used_paths.add(item["path"])
        if item["virtual"] not in sources:
            raise BuildError(f"No raw source URL for {item['virtual']}")
        item["url"] = source_url(sources[item["virtual"]])
        plan.append(item)
    if not plan:
        raise BuildError(f"Shard {shard} has no objects")
    return plan


def download_range(url: str, start: int, length: int, total: int, *, retries: int = 5, timeout: float = 60, backoff: float = 0.5, stop: threading.Event | None = None) -> tuple[bytes, int]:
    end = start + length - 1
    for attempt in range(retries):
        if stop is not None and stop.is_set():
            raise BuildError("Build cancelled after another object failed")
        try:
            request = urllib.request.Request(url, headers={
                "Range": f"bytes={start}-{end}",
                "Accept-Encoding": "identity",
                "User-Agent": "BrowserAndroidAssetBuilder/1.0",
            })
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status != 206:
                    raise BuildError(f"Raw source must support Range 206; received HTTP {response.status} for {url}")
                match = CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", "").strip())
                if not match or tuple(map(int, match.groups())) != (start, end, total):
                    raise BuildError(f"Wrong Content-Range for {url}: wanted bytes {start}-{end}/{total}")
                encoding = response.headers.get("Content-Encoding", "identity").strip().lower()
                if encoding not in ("", "identity"):
                    raise BuildError(f"Raw source applies unexpected HTTP content encoding: {encoding}")
                # The extra byte detects overlong bodies without reading an
                # accidentally returned multi-gigabyte file into memory.
                data = response.read(length + 1)
                if len(data) != length:
                    raise RetryableDownload(f"Wrong body length at {start}: got {len(data)}, wanted {length}")
                return data, attempt + 1
        except urllib.error.HTTPError as error:
            if error.code not in (408, 425, 429) and not 500 <= error.code <= 599:
                raise BuildError(f"Raw source returned HTTP {error.code}: {url}") from error
            failure = error
        except (urllib.error.URLError, OSError, http.client.IncompleteRead, RetryableDownload) as error:
            failure = error
        if attempt + 1 == retries:
            raise BuildError(f"Range download failed after {retries} attempts: {url}: {failure}") from failure
        if stop is not None and stop.wait(min(8, backoff * 2 ** attempt)):
            raise BuildError("Build cancelled after another object failed")
        if stop is None:
            time.sleep(min(8, backoff * 2 ** attempt))
    raise AssertionError("unreachable")


def build_shard(index: dict, sources: dict, shard: int, output: Path, *, jobs: int = 16, max_bytes: int = 900 * 1024 * 1024, retries: int = 5, timeout: float = 60) -> dict:
    if not 1 <= jobs <= 16:
        raise BuildError("jobs must be between 1 and 16")
    if not 1 <= retries <= 8:
        raise BuildError("retries must be between 1 and 8")
    plan = plan_shard(index, sources, shard)
    if output.exists() and any(output.iterdir()):
        raise BuildError(f"Output directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    progress_lock = threading.Lock()
    started = time.monotonic()
    completed = 0
    stored_total = 0

    def materialize(item):
        nonlocal completed, stored_total
        raw, attempts = download_range(item["url"], item["start"], item["size"], item["total"], retries=retries, timeout=timeout, stop=stop)
        digest = hashlib.sha256(raw).hexdigest()
        if digest != item["id"]:
            raise BuildError(f"Raw object failed SHA-256: {item['id']} (received {digest})")
        payload = gzip.compress(raw, compresslevel=1, mtime=0) if item["encoding"] == "gzip" else raw
        target = output / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + f".{threading.get_ident()}.part")
        temporary.write_bytes(payload)
        os.replace(temporary, target)
        with progress_lock:
            completed += 1
            stored_total += len(payload)
            if stored_total >= max_bytes:
                stop.set()
                raise BuildError(f"Shard exceeds the strict {max_bytes}-byte limit")
            print(f"[{completed}/{len(plan)}] {item['id'][:12]}: verified {len(raw)} raw bytes, wrote {len(payload)} bytes", flush=True)
        return {"id": item["id"], "path": item["path"], "rawBytes": len(raw), "storedBytes": len(payload), "attempts": attempts}

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=jobs)
    futures = [pool.submit(materialize, item) for item in plan]
    try:
        objects = [future.result() for future in concurrent.futures.as_completed(futures)]
    except BaseException:
        stop.set()
        for future in futures:
            future.cancel()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    notice = ("Required Notice: Copyright (c) 2026 Lucian Medrihan (https://github.com/1vcian/Vetro)\n\n"
              "Vetro: PolyForm Noncommercial License 1.0.0\nhttps://polyformproject.org/licenses/noncommercial/1.0.0/\n\n"
              "Android and other third-party components retain their original licenses.\n"
              "Source and license information: https://github.com/kkyian/RobloxOnline/blob/main/THIRD_PARTY.md\n"
              "Original Android image build: https://github.com/1vcian/Vetro/tree/ce9f7a8f1c303ef9d4ab98e4678994559791b1d9/guest\n"
              "Corresponding source bundles: https://1vcian.me/Vetro/sources/\n")
    (output / "NOTICE.txt").write_text(notice, encoding="utf-8")
    (output / ".nojekyll").touch()
    page = ("<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>RobloxOnline assets {shard + 1}</title><h1>RobloxOnline assets {shard + 1}</h1>"
            "<p>This site serves verified static bytes for <a href=\"https://kkyian.github.io/RobloxOnline/\">RobloxOnline</a>. "
            "Android executes in the visitor's browser. This build process runs no Android device or emulator.</p>"
            "<p><a href=\"NOTICE.txt\">Notices and source references</a> · <a href=\"build-report.json\">Build report</a></p>"
            f"<pre>{html.escape(notice)}</pre></html>\n")
    (output / "index.html").write_text(page, encoding="utf-8")
    report = {"format": "pages-shard-build", "version": 1, "shard": shard, "objects": sorted(objects, key=lambda obj: obj["id"]), "rawBytes": sum(obj["rawBytes"] for obj in objects), "storedBytes": stored_total, "seconds": round(time.monotonic() - started, 3)}
    (output / "build-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    site_bytes = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    if site_bytes >= max_bytes:
        raise BuildError(f"Published site is {site_bytes} bytes, exceeding the strict {max_bytes}-byte limit")
    print(f"Shard {shard}: {len(objects)} objects verified; site size {site_bytes} bytes", flush=True)
    return {**report, "siteBytes": site_bytes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("asset-index.json"))
    parser.add_argument("--source-map", type=Path, default=Path("source-map.json"))
    parser.add_argument("--shard", type=int, required=True, help="Zero-based shard number")
    parser.add_argument("--output", type=Path, default=Path("_site"))
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--max-mib", type=int, default=900, help="Strict published site size limit")
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()
    index = json.loads(args.index.read_text(encoding="utf-8"))
    sources = json.loads(args.source_map.read_text(encoding="utf-8"))
    if not isinstance(sources, dict):
        raise BuildError("source-map must be a JSON object mapping virtual paths to URLs")
    build_shard(index, sources, args.shard, args.output.resolve(), jobs=args.jobs, max_bytes=args.max_mib * 1024 * 1024, retries=args.retries, timeout=args.timeout)


if __name__ == "__main__":
    try:
        main()
    except (BuildError, ValueError, OSError) as error:
        raise SystemExit(f"Asset build failed: {error}") from error
