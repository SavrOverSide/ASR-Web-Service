"""Punctuation module using RUPunct_big."""
from __future__ import annotations

import sys
from typing import Callable, Optional


class Punctuator:
    """Add punctuation to Russian text using RUPunct_big model."""
    
    def __init__(self, max_words_per_chunk: int = 450):
        self.max_words = max_words_per_chunk
        self._classifier = None
        self._loaded = False
    
    def load(self) -> "Punctuator":
        """Load the punctuation model."""
        if self._loaded:
            return self
        
        import torch
        from transformers import pipeline, AutoTokenizer
        
        model_id = "RUPunct/RUPunct_big"
        tokenizer = AutoTokenizer.from_pretrained(
            model_id, strip_accents=False, add_prefix_space=True
        )
        self._classifier = pipeline(
            "ner",
            model=model_id,
            tokenizer=tokenizer,
            aggregation_strategy="first",
            device=0 if torch.cuda.is_available() else -1
        )
        self._loaded = True
        return self
    
    def punctuate(self, text: str) -> str:
        """Add punctuation to text."""
        if not text or not text.strip():
            return text
        
        if not self._loaded:
            self.load()
        
        words = text.split()
        full_tokens = []
        
        for i in range(0, len(words), self.max_words):
            segment = " ".join(words[i:i + self.max_words])
            try:
                toks = self._classifier(segment)
                full_tokens.extend(toks)
            except Exception as e:
                print(f"[!] Punctuation error: {e}", file=sys.stderr)
                return text
        
        output = []
        for tok in full_tokens:
            word = tok["word"]
            label = tok.get("entity_group", tok.get("entity"))
            if label == "LOWER_PERIOD":
                word += "."
            elif label == "LOWER_COMMA":
                word += ","
            elif label == "LOWER_QUESTION":
                word += "?"
            elif label == "LOWER_EXCLAMATION":
                word += "!"
            output.append(word)
        
        return " ".join(output)
