"""ASR Service Package - Modular speech recognition components."""

from .recognizer import ASRRecognizer
from .punctuator import Punctuator
from .audio_utils import AudioConverter

__all__ = [
    "ASRRecognizer",
    "Punctuator", 
    "AudioConverter",
]

# Diarizer is optional (requires HUGGINGFACE_TOKEN)
try:
    from .diarizer import Diarizer
    __all__.append("Diarizer")
except ImportError:
    pass

# Speaker identification modules
try:
    from .speaker_db import SpeakerDB
    from .speaker_identifier import SpeakerIdentifier
    __all__.extend(["SpeakerDB", "SpeakerIdentifier"])
except ImportError:
    pass
