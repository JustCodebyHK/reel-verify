import os
import subprocess
import uuid
from typing import Optional


def download_reel(
    reel_url: str,
    out_dir: str = "",
    cookies_path: Optional[str] = None,
) -> str:
    out_dir = out_dir or os.getenv("DOWNLOAD_TMP_DIR", "./tmp")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{uuid.uuid4().hex}.mp4")
    max_size_mb = int(os.getenv("MAX_REEL_SIZE_MB", "100"))
    cmd = [
        "yt-dlp",
        "-f",
        "mp4/best[ext=mp4]/best",
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        "--max-filesize",
        f"{max_size_mb}M",
        "-o",
        out_path,
    ]
    if cookies_path and os.path.exists(cookies_path):
        cmd.extend(["--cookies", cookies_path])
    cmd.append(reel_url)

    try:
        subprocess.run(cmd, check=True, timeout=60)
        if not os.path.exists(out_path):
            raise RuntimeError("Failed to download Instagram Reel media.")
        if os.path.getsize(out_path) > max_size_mb * 1024 * 1024:
            raise RuntimeError("Instagram Reel media exceeds the configured size limit.")
        return out_path
    except Exception:
        if os.path.exists(out_path):
            os.remove(out_path)
        raise
