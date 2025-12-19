"""Data storage module for managing recordings and transcriptions."""
from __future__ import annotations

import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List


class DataStorage:
    """Manages storage of audio recordings and transcriptions."""
    
    def __init__(self, base_dir: str = "/app/data"):
        self.base_dir = Path(base_dir)
        self.recordings_dir = self.base_dir / "recordings"
        self.transcriptions_dir = self.base_dir / "transcriptions"
        self.speakers_dir = self.base_dir / "speakers"
        
        # Ensure directories exist
        self._ensure_dirs()
    
    def _ensure_dirs(self):
        """Create necessary directories if they don't exist."""
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        self.transcriptions_dir.mkdir(parents=True, exist_ok=True)
        self.speakers_dir.mkdir(parents=True, exist_ok=True)
        (self.speakers_dir / "embeddings").mkdir(exist_ok=True)
    
    def _get_date_dir(self, base: Path) -> Path:
        """Get or create date-based subdirectory."""
        date_str = datetime.now().strftime("%Y-%m-%d")
        date_dir = base / date_str
        date_dir.mkdir(parents=True, exist_ok=True)
        return date_dir
    
    def _generate_filename(self) -> str:
        """Generate unique filename based on timestamp."""
        return datetime.now().strftime("%H-%M-%S")
    
    def save_recording(
        self, 
        source_path: str, 
        original_filename: Optional[str] = None
    ) -> Dict[str, str]:
        """
        Save audio recording to storage.
        
        Args:
            source_path: Path to the audio file to save
            original_filename: Original filename from upload
            
        Returns:
            Dict with paths to saved files
        """
        date_dir = self._get_date_dir(self.recordings_dir)
        base_name = self._generate_filename()
        
        # Determine extension from original or source
        if original_filename:
            ext = Path(original_filename).suffix or ".wav"
        else:
            ext = Path(source_path).suffix or ".wav"
        
        # Save original
        original_path = date_dir / f"{base_name}_original{ext}"
        shutil.copy2(source_path, original_path)
        
        return {
            "recording_id": f"{date_dir.name}/{base_name}",
            "original_path": str(original_path),
            "date": date_dir.name,
            "filename": base_name
        }
    
    def save_transcription(
        self,
        recording_id: str,
        text: str,
        duration_seconds: float,
        processing_time_seconds: float,
        model: str,
        punctuated: bool = False,
        diarized: bool = False,
        segments: Optional[List[Dict]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, str]:
        """
        Save transcription result to storage.
        
        Args:
            recording_id: ID from save_recording (e.g., "2024-12-19/10-52-37")
            text: Transcribed text
            duration_seconds: Audio duration
            processing_time_seconds: Processing time
            model: Model used
            punctuated: Whether punctuation was added
            diarized: Whether diarization was performed
            segments: Diarized segments (if applicable)
            metadata: Additional metadata
            
        Returns:
            Dict with paths to saved files
        """
        # Parse recording_id to get date and filename
        parts = recording_id.split("/")
        if len(parts) == 2:
            date_str, base_name = parts
        else:
            date_str = datetime.now().strftime("%Y-%m-%d")
            base_name = self._generate_filename()
        
        date_dir = self.transcriptions_dir / date_str
        date_dir.mkdir(parents=True, exist_ok=True)
        
        # Prepare full transcription data
        transcription_data = {
            "recording_id": recording_id,
            "text": text,
            "duration_seconds": duration_seconds,
            "processing_time_seconds": processing_time_seconds,
            "model": model,
            "punctuated": punctuated,
            "diarized": diarized,
            "created_at": datetime.now().isoformat(),
            "segments": segments or [],
            "metadata": metadata or {}
        }
        
        # Save JSON (full data)
        json_path = date_dir / f"{base_name}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(transcription_data, f, ensure_ascii=False, indent=2)
        
        # Save TXT (text only)
        txt_path = date_dir / f"{base_name}.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            if diarized and segments:
                # Format diarized text
                for seg in segments:
                    f.write(f"[{seg.get('speaker', 'Unknown')}] {seg.get('text', '')}\n")
            else:
                f.write(text)
        
        return {
            "transcription_id": f"{date_str}/{base_name}",
            "json_path": str(json_path),
            "txt_path": str(txt_path)
        }
    
    def get_transcription(self, transcription_id: str) -> Optional[Dict[str, Any]]:
        """Load transcription by ID."""
        parts = transcription_id.split("/")
        if len(parts) != 2:
            return None
        
        date_str, base_name = parts
        json_path = self.transcriptions_dir / date_str / f"{base_name}.json"
        
        if not json_path.exists():
            return None
        
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    
    def list_transcriptions(
        self, 
        date: Optional[str] = None, 
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """
        List transcriptions, optionally filtered by date.
        
        Args:
            date: Filter by date (YYYY-MM-DD format)
            limit: Maximum number of results
            
        Returns:
            List of transcription metadata
        """
        results = []
        
        if date:
            date_dirs = [self.transcriptions_dir / date]
        else:
            # Get all date directories, sorted newest first
            date_dirs = sorted(
                [d for d in self.transcriptions_dir.iterdir() if d.is_dir()],
                key=lambda x: x.name,
                reverse=True
            )
        
        for date_dir in date_dirs:
            if not date_dir.exists():
                continue
                
            for json_file in sorted(date_dir.glob("*.json"), reverse=True):
                if len(results) >= limit:
                    break
                    
                try:
                    with open(json_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        # Add summary info
                        results.append({
                            "id": f"{date_dir.name}/{json_file.stem}",
                            "date": date_dir.name,
                            "time": json_file.stem,
                            "text_preview": data.get("text", "")[:100] + "..." if len(data.get("text", "")) > 100 else data.get("text", ""),
                            "duration_seconds": data.get("duration_seconds", 0),
                            "model": data.get("model", ""),
                            "diarized": data.get("diarized", False),
                            "created_at": data.get("created_at", "")
                        })
                except Exception:
                    continue
        
        return results[:limit]


# Global storage instance
_storage: Optional[DataStorage] = None


def get_storage() -> DataStorage:
    """Get or create the global storage instance."""
    global _storage
    if _storage is None:
        # Use local path if /app/data doesn't exist (development)
        if Path("/app/data").exists():
            _storage = DataStorage("/app/data")
        else:
            _storage = DataStorage(str(Path(__file__).parent / "data"))
    return _storage
