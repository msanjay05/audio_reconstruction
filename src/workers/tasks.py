"""
Celery worker tasks for asynchronous audio reconstruction.

Run a worker from the project root with PYTHONPATH=src:

    celery -A workers.tasks:celery_application worker --loglevel=info

On macOS the default worker pool is ``solo`` to avoid SIGABRT from forked NumPy/librosa
workers. On Linux the default is ``prefork``. Override with CELERY_WORKER_POOL.

Broker and result backend default to Redis at redis://localhost:6379/0.
Override with CELERY_BROKER_URL and CELERY_RESULT_BACKEND environment variables.

Voice cloning uses Coqui XTTS v2. On first run the model is downloaded (~1.8 GB).
Language for synthesis is detected from the reference audio (Whisper tiny, ~75 MB on first use).
Set VOICE_CLONING_DEVICE=cuda for GPU inference when available.
Set COQUI_TOS_AGREED=1 after reviewing https://coqui.ai/cpml (non-commercial) or use a commercial license.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("COQUI_TOS_AGREED", "1")

# Applied before NumPy/BLAS initialize — required for fork-safe audio DSP on many platforms.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
if sys.platform == "darwin":
    os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")

from pathlib import Path
from typing import Optional
from uuid import uuid4

from celery import Celery

# Redis is used for both the message broker and the result backend.
DEFAULT_REDIS_URL = "redis://localhost:6379/0"
CELERY_BROKER_URL = os.environ.get("CELERY_BROKER_URL", DEFAULT_REDIS_URL)
CELERY_RESULT_BACKEND = os.environ.get("CELERY_RESULT_BACKEND", CELERY_BROKER_URL)

# Directory where reconstructed master WAV files are written.
DEFAULT_OUTPUT_DIRECTORY = Path("output")
OUTPUT_DIRECTORY = Path(
    os.environ.get("AUDIO_DETOKENIZER_OUTPUT_DIR", str(DEFAULT_OUTPUT_DIRECTORY))
)

celery_application = Celery(
    "audio_detokenizer",
    broker=CELERY_BROKER_URL,
    backend=CELERY_RESULT_BACKEND,
)

_DEFAULT_WORKER_POOL = "solo" if sys.platform == "darwin" else "prefork"
WORKER_POOL = os.environ.get("CELERY_WORKER_POOL", _DEFAULT_WORKER_POOL)

celery_application.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    result_extended=True,
    task_track_started=True,
    worker_pool=WORKER_POOL,
    worker_prefetch_multiplier=1,
)


@celery_application.task(bind=True, name="audio_detokenizer.process_audio_reconstruction")
def process_audio_reconstruction_task(
    self,
    source_audio_path: str,
    target_text: str,
    language_code: Optional[str] = None,
) -> str:
    """
    Extract acoustic context from a source file, synthesize new speech, and save the result.

    Heavy DSP dependencies are imported inside the task so the Celery parent process does not
    load librosa/NumPy before forking worker children on macOS.

    Args:
        source_audio_path: Filesystem path to the reference audio used for context extraction.
        target_text: Text content passed into the contextual synthesis pipeline.
        language_code: Optional XTTS language code (e.g. ``en``). Inferred when omitted.

    Returns:
        Absolute filesystem path to the saved master WAV output file.

    Raises:
        FileNotFoundError: If source_audio_path does not exist.
        ValueError: If inputs are invalid or audio cannot be processed.
    """
    import soundfile as sf

    from core.extractor import AcousticFeatureExtractor
    from core.synthesizer import ContextualAudioSynthesizer

    source_path = Path(source_audio_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Source audio file not found: {source_audio_path}")

    if not target_text.strip():
        raise ValueError("target_text must contain at least one non-whitespace character.")

    acoustic_context_manifest = AcousticFeatureExtractor().extract(str(source_path.resolve()))
    synthesized_waveform = ContextualAudioSynthesizer().synthesize(
        target_text=target_text,
        acoustic_context_manifest=acoustic_context_manifest,
        source_audio_path=str(source_path.resolve()),
        language_code=language_code,
    )

    audio_sample_rate_hertz = (
        acoustic_context_manifest.acoustic_environment_profile.audio_sample_rate_hertz
    )
    output_file_path = _build_output_file_path(task_identifier=self.request.id)
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    sf.write(
        file=output_file_path,
        data=synthesized_waveform,
        samplerate=audio_sample_rate_hertz,
        subtype="PCM_16",
    )

    return str(output_file_path.resolve())


def _build_output_file_path(task_identifier: Optional[str]) -> Path:
    """
    Build a unique WAV path inside the configured output directory.

    Args:
        task_identifier: Celery task id when available, otherwise None.

    Returns:
        Path for the output WAV file (parent directory may need to be created).
    """
    safe_task_suffix = (task_identifier or str(uuid4())).replace("/", "_")
    output_filename = f"reconstruction_{safe_task_suffix}.wav"
    return OUTPUT_DIRECTORY / output_filename
