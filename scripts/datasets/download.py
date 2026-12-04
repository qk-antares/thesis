"""Download one dataset group into the thesis data drive, one file at a time."""
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen
from http.client import HTTPException

DATA = Path("/media/debian/2TB/thesis/dataset")
CITEOMATIC = "https://ai2-s2-research-public.s3.us-west-2.amazonaws.com/citeomatic-2018-02-12"
BLOCK = 1024 * 1024
SPAN = 128 * BLOCK


def drive(file_id):
    return f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"


def verify(path, size, digest):
    if path.stat().st_size != size:
        raise ValueError(f"文件大小不符：{path}")
    if digest:
        algorithm, expected = digest.split(":")
        with path.open("rb") as f:
            actual = hashlib.file_digest(f, algorithm).hexdigest()
        if actual != expected:
            raise ValueError(f"{algorithm} 不符：{path}，实测 {actual}")


def fetch_part(url, partial, start, size):
    end = min(start + SPAN, size) - 1
    # Distinct URLs also avoid reusing expired signed redirects on overnight runs.
    sep = "&" if "?" in url else "?"
    request = Request(f"{url}{sep}offset={start}&end={end}&attempt_time={int(time.time())}",
                      headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=90) as response:
        if response.headers.get_content_type() == "text/html":
            raise ValueError("下载端点返回了 HTML，请检查发布页或下载配额")
        if response.status == 206:
            expected_range = f"bytes {start}-{end}/{size}"
            if response.headers.get("Content-Range") != expected_range:
                raise ValueError(f"范围不符，预期 {expected_range}，收到 {response.headers.get('Content-Range')}")
        elif response.status == 200 and start == 0:
            end = size - 1
        else:
            raise ValueError(f"服务器未提供请求的续传范围（HTTP {response.status}，起点 {start}）")
        remaining = end - start + 1
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != remaining:
            raise ValueError(f"响应长度不符，预期 {remaining}，收到 {length}")
        with partial.open("ab") as f:
            while remaining:
                chunk = response.read(min(BLOCK, remaining))
                if not chunk:
                    raise EOFError("传输提前结束")
                f.write(chunk)
                remaining -= len(chunk)


def download(path, size, source, digest=None):
    dest = DATA / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        verify(dest, size, digest)
        print(f"已校验，跳过 {path}", flush=True)
        return
    partial = dest.with_name(dest.name + ".part")
    partial.touch(exist_ok=True)
    if partial.stat().st_size > size:
        raise ValueError(f"临时文件超过预期大小：{partial}")
    if shutil.disk_usage(DATA).free < size - partial.stat().st_size:
        raise OSError(f"剩余磁盘空间不足：{path}")
    # An author's split archive can be appended into one output without a second copy.
    parts = [(source, size)] if isinstance(source, str) else source
    if sum(length for _, length in parts) != size:
        raise ValueError(f"分卷总长度不符：{path}")
    base = 0
    for url, length in parts:
        failures = 0
        while (offset := partial.stat().st_size) < base + length:
            print(f"{path}  {offset:,} / {size:,} B", flush=True)
            try:
                fetch_part(url, partial, offset - base, length)
            except (URLError, HTTPException, TimeoutError, ConnectionError, EOFError) as exc:
                failures = failures + 1 if partial.stat().st_size == offset else 1
                if failures >= 6:
                    raise
                print(f"传输中断，准备续传：{exc}", file=sys.stderr, flush=True)
                time.sleep(min(2 ** failures, 30))
            else:
                failures = 0
        base += length
    verify(partial, size, digest)
    partial.rename(dest)
    print(f"已保存 {path}  {size:,} B", flush=True)


def run(files):
    if not DATA.parent.parent.is_mount():
        raise SystemExit(f"请先挂载数据盘：{DATA.parent.parent}")
    DATA.mkdir(exist_ok=True, parents=True)
    # Lock the directory itself so two invocations cannot append to the same .part file.
    fd = os.open(DATA, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        for entry in files:
            download(*entry)
    finally:
        os.close(fd)
