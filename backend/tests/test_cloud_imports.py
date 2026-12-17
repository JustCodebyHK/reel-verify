import os
import subprocess
import sys
from pathlib import Path


BACKEND_ROOT = Path(__file__).resolve().parents[1]


def test_cloud_import_does_not_load_heavy_local_ml_modules():
    script = """
import os
os.environ['RUNTIME_PROFILE'] = 'cloud'
os.environ['LLM_PROVIDER'] = 'gemini'
os.environ.pop('QWEN_GGUF_PATH', None)
import app.main
blocked = [
    name for name in ('torch', 'transformers', 'llama_cpp', 'whisper')
    if name in __import__('sys').modules
]
assert not blocked, blocked
print('PASS')
"""
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(BACKEND_ROOT)

    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=BACKEND_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stderr
    assert "PASS" in completed.stdout
