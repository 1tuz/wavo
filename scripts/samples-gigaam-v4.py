#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Fetch and verify the three audio inputs for tests/gigaam4.rs into 3rd/samples."""

import hashlib
import tempfile
import urllib.request
from pathlib import Path

SAMPLES = {
    "ru.wav": (
        "https://raw.githubusercontent.com/handy-computer/transcribe.cpp/"
        "5bb2deb2a4afb1fd50534ecb51cfcb521ef94944/samples/ru.wav",
        "d325bb1879c0edc110b8bb04c8debef74f3575651632183ca249d1002281078e",
    ),
    "jfk.wav": (
        "https://raw.githubusercontent.com/handy-computer/transcribe.cpp/"
        "5bb2deb2a4afb1fd50534ecb51cfcb521ef94944/samples/jfk.wav",
        "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e",
    ),
    "gigaam-v4-example.wav": (
        "https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/example.wav",
        "d8aaaa18a5098d7c6de0595ae7ac1e64cacd0d4022af3595213bdaf23be77e69",
    ),
}


def fetch(path, url, expected):
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{path}: existing file has a different SHA-256; remove it to download again")
        return
    part = None
    try:
        digest = hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".part", delete=False) as output:
            part = Path(output.name)
            with urllib.request.urlopen(url, timeout=60) as response:
                while chunk := response.read(1 << 20):
                    digest.update(chunk)
                    output.write(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"{url}: SHA-256 differs from the reference audio; not installing it")
        part.replace(path)
    finally:
        if part is not None:
            part.unlink(missing_ok=True)


def main():
    root = Path(__file__).resolve().parents[1]
    destination = root / "3rd" / "samples"
    destination.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in SAMPLES.items():
        path = destination / name
        fetch(path, url, digest)
        print(f"verified: {path.relative_to(root)}")


if __name__ == "__main__":
    main()
