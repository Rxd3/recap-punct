import hashlib

import pytest

from recap_punct import download


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A local stand-in for the release page, with an empty cache."""
    folder = tmp_path / "site"
    folder.mkdir()
    for name in download.SHA256:
        (folder / name).write_text(f"content of {name}")
    sums = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.iterdir()}
    monkeypatch.setattr(download, "SHA256", sums)
    monkeypatch.setattr(download, "URL", folder.as_uri())
    monkeypatch.setenv("RECAP_PUNCT_CACHE", str(tmp_path / "cache"))
    return folder


def test_downloads_once(site):
    folder = download.published_model()
    assert {f.name for f in folder.iterdir()} == set(download.SHA256)
    for file in site.iterdir():
        file.unlink()
    assert download.published_model() == folder


def test_damaged_file_is_refused(site):
    (site / "model.onnx").write_text("something else")
    with pytest.raises(ConnectionError, match="damaged"):
        download.published_model()
    assert not list(download.cache_folder().rglob("model.onnx"))


def test_no_connection_is_explained(site):
    (site / "config.json").unlink()
    with pytest.raises(ConnectionError, match="could not download the model"):
        download.published_model()
