"""Tests for store.py -- data-URL / mime sniffing / content-addressed store."""

import base64
import builtins
import hashlib
import io
import pathlib

import pytest

import store

PNG = b"\x89PNG\r\n\x1a\n" + b"fake-png-body"
JPEG = b"\xff\xd8\xff\xe0" + b"fake-jpeg-body"
GIF = b"GIF89a" + b"fake-gif-body"
WEBP = b"RIFF\x10\x00\x00\x00WEBPVP8 " + b"fake-webp-body"


# --- data_url --------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,mime",
    [
        (b"", "image/png"),
        (b"\x00\x01\xffabc", "image/webp"),
        (b"hello world", "text/plain"),
    ],
)
def test_data_url_exact(raw, mime):
    expected = "data:" + mime + ";base64," + base64.b64encode(raw).decode("ascii")
    assert store.data_url(raw, mime) == expected


def test_data_url_known_value():
    assert store.data_url(b"hi", "image/png") == "data:image/png;base64,aGk="


# --- mime_from_magic -------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        (b"\x89PNG\r\n\x1a\n", "image/png"),
        (b"\x89PNG\r\n\x1a\n" + b"rest", "image/png"),
        (b"\xff\xd8\xff", "image/jpeg"),
        (b"\xff\xd8\xff\xe0\x00\x10JFIF", "image/jpeg"),
        (b"GIF87a", "image/gif"),
        (b"GIF89a", "image/gif"),
        (b"GIF89a\x01\x00", "image/gif"),
        (b"RIFF\x10\x00\x00\x00WEBPVP8 ", "image/webp"),
        (b"RIFF\x00\x00\x00\x00WEBP", "image/webp"),
    ],
)
def test_mime_from_magic_known_types(raw, expected):
    assert store.mime_from_magic(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"\x89PNG",
        b"\x89PNG\r\n\x1a",
        b"\xff\xd8",
        b"\xff\xd8\x00",
        b"GIF87",
        b"GIF90a",
        b"RIFF\x00\x00\x00\x00",
        b"RIFF\x00\x00\x00\x00WEB",
        b"RIFF\x00\x00\x00\x00WEBX",
        b"RIFX\x00\x00\x00\x00WEBP",
        b"JPEG data",
        b"hello world",
    ],
)
def test_mime_from_magic_unknown_and_short_bytes(raw):
    assert store.mime_from_magic(raw) is None


# --- ImageStore ------------------------------------------------------------


def test_imagestore_init_does_not_create_root(tmp_path):
    root = tmp_path / "image-store"
    store.ImageStore(root)
    assert not root.exists()


def test_imagestore_put_get_roundtrip(tmp_path):
    st = store.ImageStore(tmp_path)
    image_id, url = st.put(PNG)

    assert image_id == hashlib.sha256(PNG).hexdigest()[:32]
    assert len(image_id) == 32
    assert url == store.data_url(PNG, "image/png")
    assert st.get(image_id) == url
    stored_text = (tmp_path / f"{image_id}.dataurl").read_text(encoding="utf-8")
    assert stored_text == url
    assert stored_text == "data:image/png;base64," + base64.b64encode(PNG).decode("ascii")


@pytest.mark.parametrize(
    "raw,mime",
    [
        (PNG, "image/png"),
        (JPEG, "image/jpeg"),
        (GIF, "image/gif"),
        (WEBP, "image/webp"),
    ],
)
def test_imagestore_put_supports_detected_mimes(tmp_path, raw, mime):
    root = tmp_path / "store"
    st = store.ImageStore(root)
    image_id, url = st.put(raw)

    expected_url = "data:" + mime + ";base64," + base64.b64encode(raw).decode("ascii")
    assert image_id == hashlib.sha256(raw).hexdigest()[:32]
    assert url == expected_url
    stored = (root / f"{image_id}.dataurl").read_text(encoding="utf-8")
    assert stored == expected_url
    assert st.get(image_id) == expected_url


def test_imagestore_put_rejects_mime_less_bytes(tmp_path):
    root = tmp_path / "store"
    st = store.ImageStore(root)
    for bad in (b"", b"not an image", b"plain text", b"\x89PNG", b"\xff\xd8"):
        with pytest.raises(ValueError):
            st.put(bad)
    if root.exists():
        assert list(root.iterdir()) == []


def test_imagestore_put_is_idempotent(tmp_path):
    st = store.ImageStore(tmp_path)
    first_id, first_url = st.put(PNG)
    path = tmp_path / f"{first_id}.dataurl"
    assert path.read_text(encoding="utf-8") == first_url

    # Writing only if missing: a pre-existing file must not be rewritten.
    path.write_text("SENTINEL", encoding="utf-8")
    second_id, second_url = st.put(PNG)
    assert (second_id, second_url) == (first_id, first_url)
    assert path.read_text(encoding="utf-8") == "SENTINEL"


def test_stored_bytes_are_a_frozen_snapshot_of_the_source(tmp_path):
    """A stored image never changes when the source file is later edited: the edited bytes
    become a NEW image id and the old id still returns its original data URL."""
    st = store.ImageStore(tmp_path)
    original_id, original_url = st.put(PNG)
    assert st.get(original_id) == original_url

    edited = PNG + b"edited-bytes"
    edited_id, edited_url = st.put(edited)
    assert edited_id != original_id
    assert st.get(original_id) == original_url          # old snapshot intact
    assert st.get(edited_id) == edited_url              # new version under a new id
    # put() of the same bytes is byte-stable (same id → same url)
    again_id, again_url = st.put(PNG)
    assert (again_id, again_url) == (original_id, original_url)


def test_imagestore_get_missing_returns_none(tmp_path):
    st = store.ImageStore(tmp_path)
    assert st.get("a" * 32) is None
    assert st.get("missing_id") is None


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "../outside",
        "../" + "a" * 32,
        "a/b",
        "a\\b",
        "a.b",
        "a b",
        "a" * 81,
        "abc\n",
        "abc.dataurl",
    ],
)
def test_imagestore_get_rejects_malformed_ids(tmp_path, bad_id):
    (tmp_path / ("a" * 32 + ".dataurl")).write_text(
        "data:x;base64,LEAK", encoding="utf-8"
    )
    st = store.ImageStore(tmp_path)
    assert st.get(bad_id) is None


def test_imagestore_get_path_traversal_returns_none(tmp_path):
    root = tmp_path / "store"
    root.mkdir()
    outside_id = "b" * 32
    (tmp_path / f"{outside_id}.dataurl").write_text(
        "data:image/png;base64,LEAK", encoding="utf-8"
    )
    st = store.ImageStore(root)
    assert st.get(f"../{outside_id}") is None


def test_imagestore_get_malformed_id_returns_none_without_filesystem_access(
    tmp_path, monkeypatch
):
    root = tmp_path / "store"
    st = store.ImageStore(root)

    def boom(*args, **kwargs):
        raise AssertionError("filesystem access attempted for malformed image id")

    monkeypatch.setattr(builtins, "open", boom)
    monkeypatch.setattr(io, "open", boom)
    monkeypatch.setattr(pathlib.Path, "open", boom)
    monkeypatch.setattr(pathlib.Path, "read_text", boom)
    monkeypatch.setattr(pathlib.Path, "read_bytes", boom)
    monkeypatch.setattr(pathlib.Path, "exists", boom)
    monkeypatch.setattr(pathlib.Path, "is_file", boom)

    assert st.get("../escape") is None
    assert st.get("not a valid id!") is None
    assert st.get("") is None


def test_imagestore_persists_across_instances(tmp_path):
    first = store.ImageStore(tmp_path)
    image_id, url = first.put(JPEG)
    second = store.ImageStore(tmp_path)
    assert second.get(image_id) == url


def test_imagestore_accepts_string_root(tmp_path):
    root = str(tmp_path / "store-as-str")
    st = store.ImageStore(root)
    image_id, url = st.put(GIF)
    assert st.get(image_id) == url
    stored = (tmp_path / "store-as-str" / f"{image_id}.dataurl").read_text(
        encoding="utf-8"
    )
    assert stored == url


# --- corrupted stored values / pruning --------------------------------------


def test_imagestore_get_rejects_corrupt_stored_value(tmp_path):
    root = tmp_path / "store"
    root.mkdir()
    st = store.ImageStore(root)
    for idx, bad in enumerate([
        "",
        "not a data url",
        "data:image/png;base64,%%%%",  # invalid base64
        "data:image/png;base64,",
        "data:image/png;charset=utf-8;base64,AAAA",
        "data:application/json;base64,e30=",
    ]):
        name = f"{'c' * 30}{idx:02d}"
        (root / f"{name}.dataurl").write_text(bad, encoding="utf-8")
        assert st.get(name) is None, bad


def test_imagestore_prunes_oldest_when_over_max_files(tmp_path):
    import time

    root = tmp_path / "store"
    st = store.ImageStore(root, max_files=2)
    ids = []
    for idx in range(3):
        raw = PNG + bytes([idx])
        image_id, _url = st.put(raw)
        ids.append(image_id)
        time.sleep(0.02)
    assert st.get(ids[0]) is None
    assert st.get(ids[1]) is not None
    assert st.get(ids[2]) is not None
    assert len(list(root.glob("*.dataurl"))) == 2


def test_imagestore_put_leaves_no_temp_files(tmp_path):
    st = store.ImageStore(tmp_path)
    st.put(PNG)
    assert [p.name.rsplit(".", 1)[-1] for p in tmp_path.iterdir()] == ["dataurl"]
