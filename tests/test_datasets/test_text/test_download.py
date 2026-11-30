import io
import os
import urllib.error
from pathlib import Path

import pytest

from matchcake_opt.datasets.text import download


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(download.time, "sleep", lambda s: None)


class TestDownloadFile:
    def test_downloads_through_tmp_file(self, tmp_path, monkeypatch):
        urls = []

        def urlopen(url, timeout):
            urls.append(url)
            assert not (tmp_path / "sub" / "f.parquet").exists()
            return FakeResponse(b"content")

        monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
        path = download.download_file("http://x/f.parquet", tmp_path / "sub" / "f.parquet")
        assert path.read_bytes() == b"content"
        assert urls == ["http://x/f.parquet"]
        assert not (tmp_path / "sub" / "f.parquet.tmp").exists()

    def test_skips_existing(self, tmp_path, monkeypatch):
        (tmp_path / "f").write_bytes(b"old")
        monkeypatch.setattr(download.urllib.request, "urlopen", pytest.fail)
        assert download.download_file("http://x/f", tmp_path / "f").read_bytes() == b"old"

    def test_retries_then_raises(self, tmp_path, monkeypatch, no_sleep):
        attempts = []

        def urlopen(url, timeout):
            attempts.append(url)
            raise urllib.error.URLError("offline")

        monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
        with pytest.raises(RuntimeError, match="3 attempts"):
            download.download_file("http://x/f", tmp_path / "f", max_attempts=3)
        assert len(attempts) == 3
        assert list(tmp_path.iterdir()) == []

    def test_retry_succeeds(self, tmp_path, monkeypatch, no_sleep):
        responses = [urllib.error.URLError("flaky"), FakeResponse(b"ok")]

        def urlopen(url, timeout):
            response = responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

        monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
        assert download.download_file("http://x/f", tmp_path / "f").read_bytes() == b"ok"


class TestClimbMix:
    def test_default_dir(self, tmp_path, monkeypatch):
        monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
        assert download.default_climbmix_dir() == tmp_path / "base_data_climbmix"
        monkeypatch.delenv("NANOCHAT_BASE_DIR")
        expected = Path(os.path.expanduser("~")) / ".cache" / "nanochat" / "base_data_climbmix"
        assert download.default_climbmix_dir() == expected

    def test_shard_url_and_path(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(download, "download_file", lambda url, path, **kw: calls.append((url, path)) or path)
        download.download_climbmix_shard(12, tmp_path)
        assert calls == [(f"{download.CLIMBMIX_BASE_URL}/shard_00012.parquet", tmp_path / "shard_00012.parquet")]
        with pytest.raises(ValueError):
            download.download_climbmix_shard(download.CLIMBMIX_MAX_SHARD + 1, tmp_path)

    def test_downloads_train_shards_and_val_shard(self, tmp_path, monkeypatch):
        indices = []
        monkeypatch.setattr(
            download, "download_climbmix_shard", lambda i, data_dir, **kw: indices.append(i) or tmp_path / str(i)
        )
        paths = download.download_climbmix_shards(3, tmp_path, num_workers=2)
        assert sorted(indices) == [0, 1, 2, 6542]
        assert paths[-1] == tmp_path / "6542"
        indices.clear()
        download.download_climbmix_shards(0, tmp_path)
        assert indices == [6542]
