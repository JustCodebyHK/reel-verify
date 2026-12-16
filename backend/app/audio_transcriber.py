import whisper
import torch
import subprocess
import os


class AudioTranscriber:
    def __init__(self, model_dir: str = "./models/faster_whisper_small"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Use whisper small model for speed
        self.model = whisper.load_model("small", device=self.device)
        # Full path to ffmpeg on Windows
        self.ffmpeg_path = r"C:\Users\Harshal D\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin\ffmpeg.exe"
        # Ensure ffmpeg directory is in PATH for whisper's internal use
        self.ffmpeg_dir = r"C:\Users\Harshal D\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin"

    def transcribe(self, video_path: str) -> str:
        # Ensure ffmpeg directory is in PATH for whisper's internal ffmpeg calls
        ffmpeg_dir = self.ffmpeg_dir
        if ffmpeg_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
        
        try:
            # Extract audio using ffmpeg first
            audio_path = video_path.replace(".mp4", ".wav")
            cmd = [
                self.ffmpeg_path, "-y", "-i", video_path,
                "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                audio_path
            ]
            subprocess.run(cmd, check=True, capture_output=True, timeout=30)
            
            # Transcribe with whisper
            result = self.model.transcribe(audio_path, fp16=torch.cuda.is_available(), language="en")
            
            # Cleanup
            if os.path.exists(audio_path):
                os.remove(audio_path)
            
            return result["text"].strip()
        except Exception as e:
            print(f"Transcription error: {e}")
            return ""