"""
FastAPI boundary for asynchronous audio reconstruction.

Run with PYTHONPATH=src:

    uvicorn api.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Optional
from uuid import uuid4

from celery.result import AsyncResult
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from workers.tasks import celery_application, process_audio_reconstruction_task

DEFAULT_UPLOAD_DIRECTORY = Path("uploads")
UPLOAD_DIRECTORY = Path(
    os.environ.get("AUDIO_DETOKENIZER_UPLOAD_DIR", str(DEFAULT_UPLOAD_DIRECTORY))
)
ALLOWED_AUDIO_EXTENSIONS = frozenset({".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac"})
MAXIMUM_UPLOAD_SIZE_BYTES = int(
    os.environ.get("AUDIO_DETOKENIZER_MAX_UPLOAD_BYTES", str(50 * 1024 * 1024))
)

app = FastAPI(
    title="Audio De-Tokenizer API",
    version="1.0.0",
    description="Asynchronous acoustic context extraction and contextual reconstruction.",
)


class ReconstructionAcceptedResponse(BaseModel):
    """Response returned when a reconstruction job is queued."""

    task_id: str = Field(description="Celery task identifier for status polling.")
    status: str = Field(default="accepted", description="Enqueue status.")


class TaskState(str, Enum):
    """Normalized Celery task states exposed to API clients."""

    PENDING = "PENDING"
    STARTED = "STARTED"
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    RETRY = "RETRY"
    REVOKED = "REVOKED"


class TaskStatusResponse(BaseModel):
    """Response describing Celery task progress and output location."""

    task_id: str = Field(description="Celery task identifier.")
    state: TaskState = Field(description="Current Celery task state.")
    output_file_path: Optional[str] = Field(
        default=None,
        description="Absolute path to reconstructed audio when state is SUCCESS.",
    )
    error_message: Optional[str] = Field(
        default=None,
        description="Error detail when state is FAILURE.",
    )


@app.post(
    "/v1/reconstruct",
    response_model=ReconstructionAcceptedResponse,
    status_code=202,
)
def reconstruct_audio(
    source_audio: UploadFile = File(..., description="Reference audio for context extraction."),
    target_text: str = Form(..., description="Text to synthesize with extracted context."),
    language_code: Optional[str] = Form(
        default=None,
        description="Optional XTTS language override. When omitted, detected from source audio.",
    ),
) -> ReconstructionAcceptedResponse:
    """
    Accept a source recording and target text, enqueue reconstruction, and return the task id.

    The uploaded file is stored under a server-controlled path before the worker task starts.
    """
    normalized_target_text = target_text.strip()
    if not normalized_target_text:
        raise HTTPException(
            status_code=400,
            detail="target_text must contain at least one non-whitespace character.",
        )

    if not source_audio.filename:
        raise HTTPException(status_code=400, detail="source_audio filename is required.")

    file_extension = Path(source_audio.filename).suffix.lower()
    if file_extension not in ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported audio extension '{file_extension}'. "
                f"Allowed: {sorted(ALLOWED_AUDIO_EXTENSIONS)}"
            ),
        )

    saved_source_path = _save_uploaded_audio_securely(
        upload_file=source_audio,
        file_extension=file_extension,
    )
    if not saved_source_path.is_file():
        raise HTTPException(
            status_code=500,
            detail="Uploaded audio could not be persisted to disk.",
        )

    audio_validation_error = _validate_saved_audio_file_content(saved_source_path)
    if audio_validation_error is not None:
        saved_source_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=audio_validation_error)

    try:
        normalized_language_code = language_code.strip() if language_code else None
        celery_result = process_audio_reconstruction_task.delay(
            str(saved_source_path.resolve()),
            normalized_target_text,
            normalized_language_code,
        )
    except Exception as enqueue_error:
        saved_source_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=503,
            detail="Failed to enqueue reconstruction task. Is the Celery broker available?",
        ) from enqueue_error

    return ReconstructionAcceptedResponse(task_id=celery_result.id)


@app.get(
    "/v1/status/{task_id}",
    response_model=TaskStatusResponse,
)
async def get_reconstruction_status(task_id: str) -> TaskStatusResponse:
    """
    Return Celery task state and the reconstructed file path when processing has finished.
    """
    if not task_id.strip():
        raise HTTPException(status_code=400, detail="task_id must not be empty.")

    async_result = AsyncResult(task_id, app=celery_application)
    celery_state = async_result.state

    if celery_state == TaskState.SUCCESS.value:
        output_file_path = async_result.result
        if not isinstance(output_file_path, str):
            raise HTTPException(
                status_code=500,
                detail="Task completed but returned an invalid result payload.",
            )
        return TaskStatusResponse(
            task_id=task_id,
            state=TaskState.SUCCESS,
            output_file_path=output_file_path,
        )

    if celery_state == TaskState.FAILURE.value:
        error_message = _extract_task_error_message(async_result)
        return TaskStatusResponse(
            task_id=task_id,
            state=TaskState.FAILURE,
            error_message=error_message,
        )

    if celery_state in {state.value for state in TaskState}:
        return TaskStatusResponse(task_id=task_id, state=TaskState(celery_state))

    raise HTTPException(
        status_code=500,
        detail=f"Encountered unsupported Celery state: {celery_state}",
    )


def _save_uploaded_audio_securely(
    upload_file: UploadFile,
    file_extension: str,
) -> Path:
    """
    Persist an uploaded audio file using a server-generated path and size limits.

    Args:
        upload_file: Incoming multipart upload.
        file_extension: Validated lowercase extension including the leading dot.

    Returns:
        Absolute path to the saved file on disk.
    """
    UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)
    secure_filename = f"{uuid4()}{file_extension}"
    destination_path = (UPLOAD_DIRECTORY / secure_filename).resolve()
    upload_root = UPLOAD_DIRECTORY.resolve()

    if not str(destination_path).startswith(str(upload_root)):
        raise HTTPException(status_code=500, detail="Invalid upload destination path.")

    bytes_written = 0
    try:
        with destination_path.open("wb") as destination_file:
            while True:
                chunk = upload_file.file.read(1024 * 1024)
                if not chunk:
                    break
                bytes_written += len(chunk)
                if bytes_written > MAXIMUM_UPLOAD_SIZE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"Upload exceeds maximum allowed size of "
                            f"{MAXIMUM_UPLOAD_SIZE_BYTES} bytes."
                        ),
                    )
                destination_file.write(chunk)
    except HTTPException:
        destination_path.unlink(missing_ok=True)
        raise
    except Exception as save_error:
        destination_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="Failed to save uploaded audio file.",
        ) from save_error
    finally:
        upload_file.file.close()

    if bytes_written == 0:
        destination_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    return destination_path


def _validate_saved_audio_file_content(file_path: Path) -> Optional[str]:
    """
    Verify the saved upload contains recognizable audio container magic bytes.

    Args:
        file_path: Path to the persisted upload on disk.

    Returns:
        None when the file appears to be valid audio, otherwise an error message.
    """
    file_header = file_path.read_bytes()[:4096]
    if len(file_header) < 4:
        return "Uploaded file is too small to be a valid audio recording."

    if file_header.startswith((b"<!DOCTYPE", b"<html", b"<HTML", b"{", b"[")):
        return (
            "Uploaded file is not audio. The content looks like HTML or JSON. "
            "Ensure you upload a real .wav/.mp3/.flac file, not a web page or API response."
        )

    if _header_matches_known_audio_format(file_header):
        return None

    return (
        "Uploaded file is not a recognized audio format. "
        "Supported containers include WAV, FLAC, MP3, OGG, and MP4/M4A."
    )


def _header_matches_known_audio_format(file_header: bytes) -> bool:
    """
    Check file magic bytes against supported audio container signatures.

    Args:
        file_header: Leading bytes of the uploaded file.

    Returns:
        True when the header matches a supported audio format.
    """
    if len(file_header) >= 12 and file_header[:4] == b"RIFF" and file_header[8:12] == b"WAVE":
        return True
    if file_header[:4] == b"fLaC":
        return True
    if file_header[:4] == b"OggS":
        return True
    if file_header[:3] == b"ID3":
        return True
    if len(file_header) >= 2 and file_header[0] == 0xFF and (file_header[1] & 0xE0) == 0xE0:
        return True
    if len(file_header) >= 8 and file_header[4:8] == b"ftyp":
        return True
    if file_header[:4] == b"caff":
        return True
    return False


def _extract_task_error_message(async_result: AsyncResult) -> str:
    """
    Extract a readable error message from a failed Celery AsyncResult.

    Args:
        async_result: Celery result wrapper for the task.

    Returns:
        Human-readable error message string.
    """
    try:
        async_result.get(propagate=False, timeout=0)
    except Exception as task_error:
        return str(task_error)

    if async_result.info:
        return str(async_result.info)

    return "Task failed without an error message."
