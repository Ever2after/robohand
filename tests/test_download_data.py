import hashlib
import io
from types import SimpleNamespace

from robohand.tools import download_data


def test_http_ranges_resume_without_repeating_bytes(tmp_path, monkeypatch):
    content = b"0123456789abcdef" * (1024 * 1024)
    item = SimpleNamespace(rfilename="recordings/sample/depth.mkv", size=len(content))
    target = tmp_path / item.rfilename
    target.parent.mkdir(parents=True)
    partial = target.with_name(target.name + ".download")
    partial.write_bytes(content[:1024*1024])
    requests = []

    def open_range(request, timeout):
        bounds = request.headers["Range"].removeprefix("bytes=").split("-")
        start, end = map(int, bounds)
        requests.append((start, end))
        response = io.BytesIO(content[start:end+1])
        response.status = 206
        response.headers = {"Content-Range": f"bytes {start}-{end}/{len(content)}"}
        return response

    monkeypatch.setattr(download_data, "urlopen", open_range)
    download_data.download_http(item, "revision", tmp_path)
    assert target.read_bytes() == content
    assert requests == [(1024*1024, 9*1024*1024-1), (9*1024*1024, len(content)-1)]
    assert not partial.exists()
    download_data.download_http(item, "revision", tmp_path)
    assert len(requests) == 2  # already-complete files are reused


def test_http_empty_files(tmp_path, monkeypatch):
    def open_empty(request, timeout):
        response = io.BytesIO(b"")
        response.status = 200
        response.headers = {}
        return response

    monkeypatch.setattr(download_data, "urlopen", open_empty)
    download_data.download_http(SimpleNamespace(rfilename="empty.log", size=0), "revision", tmp_path)
    assert (tmp_path / "empty.log").read_bytes() == b""


def test_http_replaces_corrupt_complete_files(tmp_path, monkeypatch):
    content = b"valid file"
    lfs = SimpleNamespace(sha256=hashlib.sha256(content).hexdigest())
    item = SimpleNamespace(rfilename="depth.mkv", size=len(content), lfs=lfs)
    target = tmp_path / item.rfilename
    partial = target.with_suffix(".mkv.download")
    target.write_bytes(b"bad target")
    partial.write_bytes(b"bad resume")

    def open_file(request, timeout):
        response = io.BytesIO(content)
        response.status = 200
        return response

    monkeypatch.setattr(download_data, "urlopen", open_file)
    download_data.download_http(item, "revision", tmp_path)
    assert target.read_bytes() == content
    assert not partial.exists()
