import os
import subprocess
import uuid
from typing import Optional


def download_reel(
    reel_url: str,
    out_dir: str = "./tmp",
    cookies_path: Optional[str] = None,
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{uuid.uuid4().hex}.mp4")
    cmd = [
        "yt-dlp",
        "-f",
        "mp4/best[ext=mp4]/best",
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        "-o",
        out_path,
    ]
    if cookies_path and os.path.exists(cookies_path):
        cmd.extend(["--cookies", cookies_path])
    cmd.append(reel_url)

    try:
        subprocess.run(cmd, check=True, timeout=45)
        if not os.path.exists(out_path):
            raise RuntimeError("Failed to download Instagram Reel media.")
        return out_path
    except Exception:
        if os.path.exists(out_path):
            os.remove(out_path)
        raise
