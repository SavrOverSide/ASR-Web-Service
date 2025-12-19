"""FastAPI web application for speech recognition service."""
from __future__ import annotations

import os
import tempfile
import time
import uuid
import threading
from pathlib import Path
from typing import Optional, List, Dict, Any

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from asr_service.data_storage import get_storage

# Create app
app = FastAPI(
    title="ASR Service",
    description="Speech Recognition Service using GigaAM-v2",
    version="1.0.0"
)

# Add CORS and keep-alive headers
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def add_keep_alive_header(request, call_next):
    response = await call_next(request)
    response.headers["Connection"] = "keep-alive"
    response.headers["Keep-Alive"] = "timeout=300, max=1000"
    return response

# Mount static files
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Available models with detailed descriptions
AVAILABLE_MODELS = [
    {
        "id": "gigaam-v3-e2e-rnnt",
        "name": "GigaAM v3 E2E RNNT",
        "description": "Максимальная точность",
        "details": "🏆 <b>End-to-End модель максимальной точности</b>.<br><br>"
                   "• <b>Архитектура:</b> E2E RNN-Transducer (сквозное обучение)<br>"
                   "• <b>Точность:</b> ★★★★★ (максимальная)<br>"
                   "• <b>Скорость:</b> ★★★☆☆ (средняя)<br>"
                   "• <b>Применение:</b> важные записи, юридические/медицинские документы, субтитры<br>"
                   "• <b>Особенности:</b> лучшая точность, особенно на чистых записях"
    },
    {
        "id": "gigaam-v3-e2e-ctc",
        "name": "GigaAM v3 E2E CTC",
        "description": "Быстрая",
        "details": "⚡ <b>Быстрая End-to-End модель</b>.<br><br>"
                   "• <b>Архитектура:</b> E2E CTC (сквозное обучение)<br>"
                   "• <b>Точность:</b> ★★★★☆ (высокая)<br>"
                   "• <b>Скорость:</b> ★★★★☆ (быстрая)<br>"
                   "• <b>Применение:</b> быстрое распознавание, когда важна скорость<br>"
                   "• <b>Особенности:</b> E2E качество при меньшем времени обработки"
    },
]

# Global instances cache
_recognizers: Dict[str, Any] = {}
_punctuator = None
_diarizer = None
_speaker_db = None
_speaker_identifier = None


def get_recognizer(model_name: str = "gigaam-v2-rnnt"):
    """Get or create ASR recognizer instance for specific model."""
    global _recognizers
    if model_name not in _recognizers:
        from asr_service import ASRRecognizer
        recognizer = ASRRecognizer(model_name=model_name, providers=["CPUExecutionProvider"])
        recognizer.load()
        _recognizers[model_name] = recognizer
    return _recognizers[model_name]


def get_punctuator():
    """Get or create punctuator instance."""
    global _punctuator
    if _punctuator is None:
        from asr_service import Punctuator
        _punctuator = Punctuator()
        _punctuator.load()
    return _punctuator


def get_diarizer():
    """Get or create diarizer instance."""
    global _diarizer
    if _diarizer is None:
        from asr_service import Diarizer
        _diarizer = Diarizer()
        _diarizer.load()
    return _diarizer


def get_speaker_db():
    """Get or create speaker database instance."""
    global _speaker_db
    if _speaker_db is None:
        from asr_service import SpeakerDB
        _speaker_db = SpeakerDB()
    return _speaker_db


def get_speaker_identifier():
    """Get or create speaker identifier instance."""
    global _speaker_identifier
    if _speaker_identifier is None:
        from asr_service import SpeakerIdentifier
        _speaker_identifier = SpeakerIdentifier()
        _speaker_identifier.load()
    return _speaker_identifier


class TranscriptionResult(BaseModel):
    """Transcription result model."""
    text: str
    duration_seconds: float
    processing_time_seconds: float
    punctuated: bool
    model: str


class DiarizedSegment(BaseModel):
    """Diarized segment model."""
    speaker: str
    start: float
    end: float
    text: str


class DiarizedResult(BaseModel):
    """Diarization result model."""
    segments: List[DiarizedSegment]
    duration_seconds: float
    processing_time_seconds: float
    punctuated: bool
    model: str


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the main page."""
    html_path = static_dir / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>ASR Service</h1><p>Upload audio to /api/transcribe</p>")


@app.get("/api/models")
async def list_models():
    """List available ASR models."""
    return {"models": AVAILABLE_MODELS}


@app.post("/api/transcribe", response_model=TranscriptionResult)
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form("gigaam-v2-rnnt"),
    punctuate: bool = Form(False),
):
    """Transcribe uploaded audio file."""
    start_time = time.perf_counter()
    
    # Validate model
    valid_models = [m["id"] for m in AVAILABLE_MODELS]
    if model not in valid_models:
        raise HTTPException(status_code=400, detail=f"Invalid model. Choose from: {valid_models}")
    
    # Save uploaded file
    suffix = Path(file.filename).suffix if file.filename else ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    
    try:
        # Convert to WAV if needed
        from asr_service import AudioConverter
        with AudioConverter() as converter:
            wav_path = converter.convert_to_wav(tmp_path)
            duration = converter.get_duration(wav_path)
            
            # Recognize
            recognizer = get_recognizer(model)
            text = recognizer.recognize(wav_path)
            
            # Optionally add punctuation
            if punctuate and text:
                punctuator = get_punctuator()
                text = punctuator.punctuate(text)
        
        processing_time = time.perf_counter() - start_time
        
        # Save recording and transcription
        try:
            storage = get_storage()
            recording_info = storage.save_recording(tmp_path, file.filename)
            storage.save_transcription(
                recording_id=recording_info["recording_id"],
                text=text,
                duration_seconds=duration,
                processing_time_seconds=round(processing_time, 2),
                model=model,
                punctuated=punctuate,
                diarized=False
            )
        except Exception as save_err:
            # Log but don't fail the request
            print(f"Warning: Failed to save transcription: {save_err}")
        
        return TranscriptionResult(
            text=text,
            duration_seconds=duration,
            processing_time_seconds=round(processing_time, 2),
            punctuated=punctuate,
            model=model
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        try:
            os.unlink(tmp_path)
        except:
            pass


@app.post("/api/transcribe/diarize", response_model=DiarizedResult)
async def transcribe_with_diarization(
    file: UploadFile = File(...),
    model: str = Form("gigaam-v2-rnnt"),
    punctuate: bool = Form(False),
):
    """Transcribe with speaker diarization."""
    start_time = time.perf_counter()
    
    # Check for HuggingFace token
    if not os.getenv("HUGGINGFACE_TOKEN"):
        raise HTTPException(
            status_code=400, 
            detail="HUGGINGFACE_TOKEN environment variable not set. Required for diarization."
        )
    
    # Validate model
    valid_models = [m["id"] for m in AVAILABLE_MODELS]
    if model not in valid_models:
        raise HTTPException(status_code=400, detail=f"Invalid model. Choose from: {valid_models}")
    
    # Save uploaded file
    suffix = Path(file.filename).suffix if file.filename else ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    
    try:
        from asr_service import AudioConverter, Diarizer
        
        with AudioConverter() as converter:
            wav_path = converter.convert_to_wav(tmp_path)
            duration = converter.get_duration(wav_path)
            
            # Diarize
            diarizer = get_diarizer()
            diar_segments = diarizer.diarize(wav_path)
            
            # Get speaker identifier and database for identification
            speaker_db = get_speaker_db()
            has_enrolled_speakers = len(speaker_db.get_all_speakers()) > 0
            identifier = get_speaker_identifier() if has_enrolled_speakers else None
            
            # Cache for speaker identification (SPEAKER_00 -> identified name)
            speaker_name_cache: Dict[str, str] = {}
            
            # Recognize each segment
            recognizer = get_recognizer(model)
            punctuator = get_punctuator() if punctuate else None
            
            result_segments = []
            for seg in diar_segments:
                seg_path = converter.extract_segment(wav_path, seg["start"], seg["end"])
                text = recognizer.recognize(seg_path)
                
                if punctuate and text and punctuator:
                    text = punctuator.punctuate(text)
                
                # Identify speaker if we have enrolled speakers
                speaker_label = seg["speaker"]
                if identifier and speaker_label not in speaker_name_cache:
                    try:
                        embedding = identifier.extract_embedding(seg_path)
                        match = speaker_db.find_speaker(embedding, threshold=0.9)  # Increased threshold
                        print(f"[DEBUG] Segment {seg['start']:.1f}-{seg['end']:.1f}s: match={match}")
                        if match:
                            speaker_name_cache[speaker_label] = match[1]  # name
                        else:
                            speaker_name_cache[speaker_label] = speaker_label
                    except Exception as e:
                        print(f"[DEBUG] Speaker ID error: {e}")
                        speaker_name_cache[speaker_label] = speaker_label
                
                display_name = speaker_name_cache.get(speaker_label, speaker_label)
                
                if text.strip():
                    result_segments.append(DiarizedSegment(
                        speaker=display_name,
                        start=round(seg["start"], 2),
                        end=round(seg["end"], 2),
                        text=text
                    ))
            
            # Merge contiguous
            merged = Diarizer.merge_contiguous([s.dict() for s in result_segments])
            result_segments = [DiarizedSegment(**s) for s in merged]
        
        processing_time = time.perf_counter() - start_time
        
        # Combine all text for summary
        full_text = " ".join([s.text for s in result_segments])
        
        # Save recording and transcription
        try:
            storage = get_storage()
            recording_info = storage.save_recording(tmp_path, file.filename)
            storage.save_transcription(
                recording_id=recording_info["recording_id"],
                text=full_text,
                duration_seconds=duration,
                processing_time_seconds=round(processing_time, 2),
                model=model,
                punctuated=punctuate,
                diarized=True,
                segments=[s.dict() for s in result_segments]
            )
        except Exception as save_err:
            print(f"Warning: Failed to save transcription: {save_err}")
        
        return DiarizedResult(
            segments=result_segments,
            duration_seconds=duration,
            processing_time_seconds=round(processing_time, 2),
            punctuated=punctuate,
            model=model
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        try:
            os.unlink(tmp_path)
        except:
            pass


@app.get("/api/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}


# ============ Transcription History API ============

@app.get("/api/transcriptions")
async def list_transcriptions(date: Optional[str] = None, limit: int = 50):
    """
    List saved transcriptions.
    
    Args:
        date: Filter by date (YYYY-MM-DD format)
        limit: Maximum number of results (default 50)
    """
    try:
        storage = get_storage()
        transcriptions = storage.list_transcriptions(date=date, limit=limit)
        return {"transcriptions": transcriptions, "count": len(transcriptions)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/transcriptions/{date}/{filename}")
async def get_transcription(date: str, filename: str):
    """Get a specific transcription by ID."""
    try:
        storage = get_storage()
        transcription_id = f"{date}/{filename}"
        result = storage.get_transcription(transcription_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Transcription not found")
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============ Async Task Processing ============

# In-memory task storage (for simplicity, use Redis in production)
_tasks: Dict[str, Dict[str, Any]] = {}

class TaskSubmitResult(BaseModel):
    """Result of submitting an async task."""
    task_id: str
    status: str
    message: str


class TaskStatusResult(BaseModel):
    """Status of an async task."""
    task_id: str
    status: str  # pending, processing, completed, failed
    progress: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


def process_diarization_task(task_id: str, file_path: str, model: str, punctuate: bool, original_filename: str):
    """Background worker for diarization."""
    try:
        _tasks[task_id]["status"] = "processing"
        _tasks[task_id]["progress"] = "🔊 Загрузка и анализ аудио..."
        
        start_time = time.perf_counter()
        
        from asr_service import AudioConverter, Diarizer
        
        with AudioConverter() as converter:
            wav_path = converter.convert_to_wav(file_path)
            duration = converter.get_duration(wav_path)
            
            _tasks[task_id]["progress"] = "👥 Определение спикеров..."
            
            # Diarize
            diarizer = get_diarizer()
            diar_segments = diarizer.diarize(wav_path)
            
            # Get speaker identifier
            speaker_db = get_speaker_db()
            has_enrolled_speakers = len(speaker_db.get_all_speakers()) > 0
            identifier = get_speaker_identifier() if has_enrolled_speakers else None
            
            speaker_name_cache: Dict[str, str] = {}
            
            _tasks[task_id]["progress"] = "🎯 Распознавание речи..."
            
            # Recognize each segment
            recognizer = get_recognizer(model)
            punctuator = get_punctuator() if punctuate else None
            
            result_segments = []
            for i, seg in enumerate(diar_segments):
                _tasks[task_id]["progress"] = f"🎯 Распознавание сегмента {i+1}/{len(diar_segments)}..."
                
                seg_path = converter.extract_segment(wav_path, seg["start"], seg["end"])
                text = recognizer.recognize(seg_path)
                
                if punctuate and text and punctuator:
                    text = punctuator.punctuate(text)
                
                speaker_label = seg["speaker"]
                if identifier and speaker_label not in speaker_name_cache:
                    try:
                        embedding = identifier.extract_embedding(seg_path)
                        match = speaker_db.find_speaker(embedding, threshold=0.9)
                        if match:
                            speaker_name_cache[speaker_label] = match[1]
                        else:
                            speaker_name_cache[speaker_label] = speaker_label
                    except:
                        speaker_name_cache[speaker_label] = speaker_label
                
                display_name = speaker_name_cache.get(speaker_label, speaker_label)
                
                if text.strip():
                    result_segments.append({
                        "speaker": display_name,
                        "start": round(seg["start"], 2),
                        "end": round(seg["end"], 2),
                        "text": text
                    })
            
            # Merge contiguous
            merged = Diarizer.merge_contiguous(result_segments)
            
        processing_time = time.perf_counter() - start_time
        
        # Save to storage
        try:
            storage = get_storage()
            full_text = " ".join([s["text"] for s in merged])
            recording_info = storage.save_recording(file_path, original_filename)
            storage.save_transcription(
                recording_id=recording_info["recording_id"],
                text=full_text,
                duration_seconds=duration,
                processing_time_seconds=round(processing_time, 2),
                model=model,
                punctuated=punctuate,
                diarized=True,
                segments=merged
            )
        except:
            pass
        
        _tasks[task_id]["status"] = "completed"
        _tasks[task_id]["progress"] = "✅ Готово!"
        _tasks[task_id]["result"] = {
            "segments": merged,
            "duration_seconds": duration,
            "processing_time_seconds": round(processing_time, 2),
            "punctuated": punctuate,
            "model": model
        }
        
    except Exception as e:
        _tasks[task_id]["status"] = "failed"
        _tasks[task_id]["error"] = str(e)
    finally:
        # Cleanup temp file
        try:
            os.unlink(file_path)
        except:
            pass


@app.post("/api/transcribe/diarize/async", response_model=TaskSubmitResult)
async def transcribe_diarize_async(
    file: UploadFile = File(...),
    model: str = Form("gigaam-v3-e2e-rnnt"),
    punctuate: bool = Form(False),
):
    """Submit diarization task for async processing."""
    # Validate model
    valid_models = [m["id"] for m in AVAILABLE_MODELS]
    if model not in valid_models:
        raise HTTPException(status_code=400, detail=f"Invalid model. Choose from: {valid_models}")
    
    # Check for HuggingFace token
    if not os.getenv("HUGGINGFACE_TOKEN"):
        raise HTTPException(status_code=400, detail="HUGGINGFACE_TOKEN not set")
    
    # Save uploaded file (will be cleaned up by worker)
    suffix = Path(file.filename).suffix if file.filename else ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    
    # Create task
    task_id = str(uuid.uuid4())[:8]
    _tasks[task_id] = {
        "status": "pending",
        "progress": "📤 Файл загружен, ожидание обработки...",
        "result": None,
        "error": None,
        "created_at": time.time()
    }
    
    # Start background thread
    thread = threading.Thread(
        target=process_diarization_task,
        args=(task_id, tmp_path, model, punctuate, file.filename)
    )
    thread.daemon = True
    thread.start()
    
    return TaskSubmitResult(
        task_id=task_id,
        status="pending",
        message="Задача создана. Используйте /api/tasks/{task_id} для проверки статуса."
    )


@app.get("/api/tasks/{task_id}", response_model=TaskStatusResult)
async def get_task_status(task_id: str):
    """Get status of an async task."""
    if task_id not in _tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    
    task = _tasks[task_id]
    return TaskStatusResult(
        task_id=task_id,
        status=task["status"],
        progress=task.get("progress"),
        result=task.get("result"),
        error=task.get("error")
    )


# ============ Speaker Management API ============

class SpeakerInfo(BaseModel):
    """Speaker information model."""
    id: str
    name: str


class SpeakerEnrollResult(BaseModel):
    """Speaker enrollment result."""
    id: str
    name: str
    message: str


@app.get("/api/speakers", response_model=List[SpeakerInfo])
async def list_speakers():
    """List all enrolled speakers."""
    speaker_db = get_speaker_db()
    speakers = speaker_db.get_all_speakers()
    return [SpeakerInfo(**s) for s in speakers]


@app.post("/api/speakers/enroll", response_model=SpeakerEnrollResult)
async def enroll_speaker(
    file: UploadFile = File(...),
    name: str = Form(...),
):
    """Enroll a new speaker with voice sample.
    
    Upload an audio file (5-30 seconds of speech) and provide the speaker's name.
    The system will extract a voice embedding for future identification.
    """
    if not name or not name.strip():
        raise HTTPException(status_code=400, detail="Speaker name is required")
    
    # Save uploaded file
    suffix = Path(file.filename).suffix if file.filename else ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    
    try:
        from asr_service import AudioConverter
        
        with AudioConverter() as converter:
            wav_path = converter.convert_to_wav(tmp_path)
            duration = converter.get_duration(wav_path)
            
            # Check duration
            if duration < 3:
                raise HTTPException(
                    status_code=400, 
                    detail="Audio too short. Please provide at least 3 seconds of speech."
                )
            if duration > 60:
                raise HTTPException(
                    status_code=400,
                    detail="Audio too long. Please provide at most 60 seconds of speech."
                )
            
            # Extract embedding
            identifier = get_speaker_identifier()
            embedding = identifier.extract_embedding(wav_path)
            
            # Save to database
            speaker_db = get_speaker_db()
            speaker_id = speaker_db.add_speaker(name.strip(), embedding)
        
        return SpeakerEnrollResult(
            id=speaker_id,
            name=name.strip(),
            message=f"Speaker '{name.strip()}' enrolled successfully"
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        try:
            os.unlink(tmp_path)
        except:
            pass


@app.delete("/api/speakers/{speaker_id}")
async def delete_speaker(speaker_id: str):
    """Delete an enrolled speaker."""
    speaker_db = get_speaker_db()
    
    if speaker_db.delete_speaker(speaker_id):
        return {"message": f"Speaker {speaker_id} deleted successfully"}
    else:
        raise HTTPException(status_code=404, detail="Speaker not found")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
