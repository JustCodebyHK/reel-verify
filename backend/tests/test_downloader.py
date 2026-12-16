import subprocess

import pytest

from app.downloader import download_reel


def test_failed_download_removes_partial_media(monkeypatch, tmp_path):
    def fake_run(command, **kwargs):
        output_path = command[command.index("-o") + 1]
        with open(output_path, "wb") as output:
            output.write(b"partial")
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr("app.downloader.subprocess.run", fake_run)

    with pytest.raises(subprocess.CalledProcessError):
        download_reel(
            "https://www.instagram.com/reel/test123/",
            out_dir=str(tmp_path),
        )

    assert list(tmp_path.iterdir()) == []
