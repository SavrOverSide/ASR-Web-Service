"""Speaker database for storing and managing voice embeddings."""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np


class SpeakerDB:
    """JSON-based speaker database with voice embeddings."""
    
    def __init__(self, db_path: str = None):
        if db_path is None:
            db_path = Path(__file__).parent.parent / "speakers.json"
        self.db_path = Path(db_path)
        self._speakers: Dict[str, Dict[str, Any]] = {}
        self._load()
    
    def _load(self) -> None:
        """Load speakers from JSON file."""
        if self.db_path.exists():
            try:
                with open(self.db_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self._speakers = data.get("speakers", {})
            except (json.JSONDecodeError, IOError):
                self._speakers = {}
    
    def _save(self) -> None:
        """Save speakers to JSON file."""
        with open(self.db_path, "w", encoding="utf-8") as f:
            json.dump({"speakers": self._speakers}, f, ensure_ascii=False, indent=2)
    
    def add_speaker(self, name: str, embedding: List[float]) -> str:
        """Add a new speaker with voice embedding.
        
        Args:
            name: Speaker's name
            embedding: Voice embedding vector
            
        Returns:
            Speaker ID
        """
        speaker_id = str(uuid.uuid4())[:8]
        self._speakers[speaker_id] = {
            "id": speaker_id,
            "name": name,
            "embedding": embedding,
        }
        self._save()
        return speaker_id
    
    def get_all_speakers(self) -> List[Dict[str, Any]]:
        """Get list of all speakers (without embeddings for API response)."""
        return [
            {"id": s["id"], "name": s["name"]}
            for s in self._speakers.values()
        ]
    
    def get_speaker(self, speaker_id: str) -> Optional[Dict[str, Any]]:
        """Get speaker by ID."""
        return self._speakers.get(speaker_id)
    
    def delete_speaker(self, speaker_id: str) -> bool:
        """Delete speaker by ID."""
        if speaker_id in self._speakers:
            del self._speakers[speaker_id]
            self._save()
            return True
        return False
    
    def find_speaker(
        self, 
        embedding: List[float], 
        threshold: float = 0.25
    ) -> Optional[Tuple[str, str, float]]:
        """Find matching speaker by voice embedding.
        
        Uses cosine distance (lower = more similar).
        
        Args:
            embedding: Voice embedding to match
            threshold: Maximum distance threshold (0.25 = fairly strict)
            
        Returns:
            Tuple of (speaker_id, speaker_name, distance) or None if no match
        """
        if not self._speakers:
            return None
        
        embedding_arr = np.array(embedding)
        best_match = None
        best_distance = float("inf")
        
        for speaker in self._speakers.values():
            stored_embedding = np.array(speaker["embedding"])
            
            # Cosine distance
            similarity = np.dot(embedding_arr, stored_embedding) / (
                np.linalg.norm(embedding_arr) * np.linalg.norm(stored_embedding)
            )
            distance = 1 - similarity
            
            if distance < best_distance:
                best_distance = distance
                best_match = speaker
        
        if best_match and best_distance <= threshold:
            return (best_match["id"], best_match["name"], float(best_distance))
        
        return None
    
    def get_all_embeddings(self) -> Dict[str, Tuple[str, List[float]]]:
        """Get all speaker embeddings for batch matching.
        
        Returns:
            Dict mapping speaker_id to (name, embedding)
        """
        return {
            s["id"]: (s["name"], s["embedding"])
            for s in self._speakers.values()
        }
