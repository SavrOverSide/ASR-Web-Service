"""Speaker identification using SpeechBrain embeddings."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any
import numpy as np


class SpeakerIdentifier:
    """Extract voice embeddings and identify speakers using SpeechBrain."""
    
    def __init__(self):
        self._encoder = None
        self._device = None
    
    def load(self) -> "SpeakerIdentifier":
        """Load the speaker embedding model."""
        if self._encoder is not None:
            return self
        
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        
        # Determine device
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load ECAPA-TDNN model (state-of-the-art speaker embedding)
        self._encoder = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="pretrained_models/spkrec-ecapa-voxceleb",
            run_opts={"device": self._device}
        )
        
        return self
    
    def extract_embedding(self, audio_path: str) -> List[float]:
        """Extract speaker embedding from audio file.
        
        Args:
            audio_path: Path to audio file (WAV format preferred)
            
        Returns:
            192-dimensional speaker embedding as list
        """
        if self._encoder is None:
            self.load()
        
        import torchaudio
        import torch
        
        # Load audio file
        waveform, sample_rate = torchaudio.load(audio_path)
        
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # Resample to 16kHz if needed (model expects 16kHz)
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
        
        # Move to device and get embedding
        waveform = waveform.to(self._device)
        embedding = self._encoder.encode_batch(waveform)
        
        # Convert to numpy and flatten
        embedding_np = embedding.squeeze().cpu().numpy()
        
        return embedding_np.tolist()
    
    def extract_embedding_from_segment(
        self, 
        audio_path: str, 
        start: float, 
        end: float
    ) -> Optional[List[float]]:
        """Extract embedding from a specific audio segment.
        
        Args:
            audio_path: Path to audio file
            start: Start time in seconds
            end: End time in seconds
            
        Returns:
            Embedding or None if segment too short
        """
        if end - start < 0.5:  # Minimum 0.5 seconds needed
            return None
        
        if self._encoder is None:
            self.load()
        
        import torchaudio
        import torch
        
        # Load audio
        waveform, sample_rate = torchaudio.load(audio_path)
        
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # Extract segment
        start_sample = int(start * sample_rate)
        end_sample = int(end * sample_rate)
        segment = waveform[:, start_sample:end_sample]
        
        if segment.shape[1] < sample_rate * 0.5:  # Less than 0.5 sec
            return None
        
        # Move to device and get embedding
        segment = segment.to(self._device)
        embedding = self._encoder.encode_batch(segment)
        embedding_np = embedding.squeeze().cpu().numpy()
        
        return embedding_np.tolist()
    
    def identify_from_db(
        self, 
        embedding: List[float], 
        speaker_db: "SpeakerDB",
        threshold: float = 0.25
    ) -> Optional[Tuple[str, str, float]]:
        """Identify speaker from database.
        
        Args:
            embedding: Voice embedding to match
            speaker_db: Speaker database instance
            threshold: Cosine distance threshold
            
        Returns:
            (speaker_id, speaker_name, distance) or None
        """
        return speaker_db.find_speaker(embedding, threshold)
