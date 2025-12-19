"""Speaker diarization module using pyannote.audio."""
from __future__ import annotations

import os
import sys
from typing import List, Dict, Any, Optional


class Diarizer:
    """Speaker diarization using pyannote speaker-diarization-3.1."""
    
    def __init__(self, min_segment_duration: float = 0.3):
        self.min_segment_duration = min_segment_duration
        self._pipeline = None
        self._token = os.getenv("HUGGINGFACE_TOKEN")
    
    def load(self) -> "Diarizer":
        """Load the diarization pipeline."""
        if self._pipeline is not None:
            return self
        
        if not self._token:
            raise ValueError("HUGGINGFACE_TOKEN environment variable not set")
        
        # Set HF_TOKEN for huggingface_hub (works with all pyannote versions)
        os.environ["HF_TOKEN"] = self._token
        
        import torch
        from pyannote.audio import Pipeline
        
        self._pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1"
        )
        
        # Try to use GPU
        try:
            if torch.cuda.is_available():
                self._pipeline.to(torch.device("cuda"))
                torch.cuda.empty_cache()
        except RuntimeError:
            pass  # Fall back to CPU
        
        return self
    
    def diarize(self, audio_path: str) -> List[Dict[str, Any]]:
        """Perform speaker diarization on audio file."""
        if self._pipeline is None:
            self.load()
        
        diar = self._pipeline(audio_path)
        segments = []
        
        for turn, _, speaker in diar.itertracks(yield_label=True):
            duration = turn.end - turn.start
            if duration >= self.min_segment_duration:
                segments.append({
                    "speaker": speaker,
                    "start": turn.start,
                    "end": turn.end,
                })
        
        return segments
    
    @staticmethod
    def merge_contiguous(segments: List[Dict[str, Any]], max_gap: float = 2.0) -> List[Dict[str, Any]]:
        """Merge contiguous segments from the same speaker."""
        if not segments:
            return []
        
        filtered = [s for s in segments if s.get("text", "").strip() or "text" not in s]
        if not filtered:
            return []
        
        merged = [filtered[0].copy()]
        for seg in filtered[1:]:
            last = merged[-1]
            if seg["speaker"] == last["speaker"] and (seg["start"] - last["end"]) < max_gap:
                last["end"] = seg["end"]
                if "text" in seg and "text" in last:
                    last["text"] += " " + seg["text"]
            else:
                merged.append(seg.copy())
        
        return merged
