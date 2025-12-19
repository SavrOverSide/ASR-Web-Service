"""ASR Recognizer module using GigaAM via onnx-asr."""
from __future__ import annotations

import sys
from typing import List, Optional, Any


class ASRRecognizer:
    """Speech recognition using GigaAM-v2 RNNT model."""
    
    def __init__(
        self,
        model_name: str = "gigaam-v2-rnnt",
        providers: Optional[List[str]] = None,
    ):
        self.model_name = model_name
        self.providers = providers or ["CPUExecutionProvider"]
        self._model = None
        self._ort = None
        self._onnx_asr = None
    
    def load(self) -> "ASRRecognizer":
        """Load the ASR model."""
        if self._model is not None:
            return self
        
        # Strict import order to avoid shared lib conflicts
        import onnxruntime as ort
        import onnx_asr
        
        self._ort = ort
        self._onnx_asr = onnx_asr
        
        sess_opts = ort.SessionOptions()
        sess_opts.enable_mem_pattern = False
        sess_opts.enable_cpu_mem_arena = False
        
        self._model = onnx_asr.load_model(
            self.model_name,
            providers=self.providers,
            sess_options=sess_opts
        )
        return self
    
    def recognize(self, audio_path: str, language: str = "auto") -> str:
        """Recognize speech from audio file."""
        if self._model is None:
            self.load()
        
        lang = None if language == "auto" else language
        raw = self._model.recognize([audio_path], language=lang)
        items = list(raw) if not isinstance(raw, list) else raw
        
        return " ".join(
            item.text if hasattr(item, "text") else str(item)
            for item in items if item
        ).strip()
    
    def recognize_with_vad(self, audio_path: str, language: str = "auto") -> str:
        """Recognize speech with Voice Activity Detection."""
        if self._model is None:
            self.load()
        
        vad = self._onnx_asr.load_vad(providers=self.providers)
        model_with_vad = self._model.with_vad(vad)
        
        lang = None if language == "auto" else language
        raw = model_with_vad.recognize([audio_path], language=lang)
        items = list(raw) if not isinstance(raw, list) else raw
        
        return " ".join(
            item.text if hasattr(item, "text") else str(item)
            for item in items if item
        ).strip()
