import io
import tarfile
import pytest
from scripts.download_data import extract_bottle, official_url


def test_official_hosts_only():
    assert official_url("https://www.mvtec.com/download")
    assert official_url("https://mvtec-datasets.com/file")
    assert not official_url("https://mvtec.com.evil.example/file")
    assert not official_url("http://mvtec.com/file")


def test_archive_traversal_is_rejected(tmp_path):
    archive = tmp_path / "bad.tar"
    with tarfile.open(archive, "w") as out:
        item = tarfile.TarInfo("bottle/../../escape.png")
        item.size = 4
        out.addfile(item, io.BytesIO(b"test"))
    with pytest.raises(ValueError):
        extract_bottle(archive, tmp_path / "data")
    assert not (tmp_path / "escape.png").exists()
