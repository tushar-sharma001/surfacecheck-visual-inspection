import zipfile
import pytest
from scripts.download_data import extract_archive, official_url


def test_official_hosts_only():
    assert official_url("https://go.vicos.si/kolektorsdd2")
    assert official_url("https://data.vicos.si/datasets/file.zip")
    assert not official_url("https://vicos.si.evil.example/file")
    assert not official_url("http://vicos.si/file")


def test_archive_traversal_is_rejected(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as out:
        out.writestr("../../escape.png", b"test")
    with pytest.raises(ValueError):
        extract_archive(archive, tmp_path / "data")
    assert not (tmp_path / "escape.png").exists()
