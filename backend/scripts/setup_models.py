import os
import subprocess
from huggingface_hub import snapshot_download

os.makedirs("./models", exist_ok=True)

print("[1/3] Downloading AI-generated visual detector...")
snapshot_download(
    repo_id="Ateeqq/ai-vs-human-image-detector",
    local_dir="./models/ai_image_detector",
)

print("[2/3] Downloading faster-whisper-small...")
snapshot_download(
    repo_id="Systran/faster-whisper-small",
    local_dir="./models/faster_whisper_small",
)

print("[3/3] Exporting Qwen3-VL-2B-Instruct to OpenVINO INT4...")
subprocess.run(
    [
        "optimum-cli",
        "export",
        "openvino",
        "--model",
        "Qwen/Qwen3-VL-2B-Instruct",
        "--task",
        "image-text-to-text",
        "--weight-format",
        "int4",
        "--group-size",
        "128",
        "--ratio",
        "1.0",
        "./models/qwen3_vl_2b_ov_int4",
    ],
    check=True,
)
print("All models downloaded and quantized successfully.")