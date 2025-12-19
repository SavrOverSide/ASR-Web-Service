"""Audio utilities for format conversion and segment extraction."""
from __future__ import annotations

import os
import shlex
import shutil
import tempfile
from pathlib import Path
from typing import List, Tuple

FFMPEG = shutil.which("ffmpeg")
FFMPEG_ARGS = ["-loglevel", "error", "-y"]
SUPPORTED_WAV = {".wav", ".wave"}


class AudioConverter:
    """Audio conversion and manipulation utilities."""
    
    def __init__(self):
        if FFMPEG is None:
            raise RuntimeError("ffmpeg not found in PATH")
        self._tmp_files: List[Path] = []
    
    def convert_to_wav(self, input_path: str | Path, sample_rate: int = 16000) -> str:
        """Convert audio file to WAV format (16kHz mono)."""
        p = Path(input_path)
        if p.suffix.lower() in SUPPORTED_WAV:
            return str(p)
        
        _, tmp = tempfile.mkstemp(suffix=".wav")
        self._run_ffmpeg(["-i", str(p), "-ar", str(sample_rate), "-ac", "1"], [tmp])
        self._tmp_files.append(Path(tmp))
        return tmp
    
    def extract_segment(self, wav_path: str, start: float, end: float) -> str:
        """Extract segment from WAV file."""
        _, tmp = tempfile.mkstemp(suffix=".wav")
        self._run_ffmpeg([
            "-i", wav_path,
            "-avoid_negative_ts", "1",
            "-ss", str(start),
            "-to", str(end),
            "-ar", "16000",
            "-ac", "1"
        ], [tmp])
        self._tmp_files.append(Path(tmp))
        return tmp
    
    def get_duration(self, audio_path: str) -> float:
        """Get audio duration in seconds."""
        try:
            import soundfile as sf
            info = sf.info(audio_path)
            return info.frames / info.samplerate
        except Exception:
            ffprobe = shutil.which("ffprobe")
            if ffprobe is None:
                raise RuntimeError("ffprobe not found")
            import subprocess
            proc = subprocess.run([
                ffprobe, "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", audio_path
            ], stdout=subprocess.PIPE, text=True, check=True)
            return float(proc.stdout.strip())
    
    def cleanup(self) -> None:
        """Remove temporary files."""
        for f in self._tmp_files:
            f.unlink(missing_ok=True)
        self._tmp_files.clear()
    
    def _run_ffmpeg(self, inputs: List[str], outputs: List[str]) -> None:
        cmd = [FFMPEG] + FFMPEG_ARGS + inputs + outputs
        cmd_str = " ".join(shlex.quote(s) for s in cmd)
        ret = os.system(cmd_str)
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed with code {ret}")
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        self.cleanup()
