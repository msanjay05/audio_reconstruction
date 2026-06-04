# Audio De-Tokenizer

Asynchronous pipeline that extracts acoustic context from a reference recording, synthesizes new speech in the same voice (Coqui XTTS v2), and reapplies room and prosody characteristics from an `AcousticContextManifest`.

## Architecture

```
POST /v1/reconstruct  →  FastAPI saves upload  →  Celery task
                                                      │
                      ┌───────────────────────────────┴───────────────────────────────┐
                      ▼                                                               ▼
           AcousticFeatureExtractor                              ContextualAudioSynthesizer
           (librosa / scipy DSP)                                 ├─ VoiceCloningEngine (XTTS v2)
                      │                                          └─ Room / energy / noise post-processing
                      ▼
           AcousticContextManifest
```

## Requirements

- Python 3.9+ (3.10+ recommended for latest `coqui-tts`)
- Redis (broker and result backend)
- ~2 GB disk for the XTTS model on first run

## Setup

```bash
cd audio-detokenizer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export PYTHONPATH=src
export COQUI_TOS_AGREED=1   # CPML: https://coqui.ai/cpml (non-commercial) or commercial license
```

## Run

Three terminals from the project root:

```bash
# 1. Redis
redis-server

# 2. Celery worker (macOS defaults to solo pool)
export PYTHONPATH=src COQUI_TOS_AGREED=1
celery -A workers.tasks:celery_application worker --loglevel=info

# 3. API
export PYTHONPATH=src
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Optional GPU for voice cloning:

```bash
export VOICE_CLONING_DEVICE=cuda
```

## API

### Enqueue reconstruction

English:

```bash
curl -X POST 'http://localhost:8000/v1/reconstruct' \
  -F 'source_audio=@/path/to/reference.wav' \
  -F 'target_text=A computer terminal.'
```

Hindi (language is detected from the reference audio automatically):

```bash
curl -X POST 'http://localhost:8000/v1/reconstruct' \
  -F 'source_audio=@/path/to/hindi_reference.wav' \
  -F 'target_text=यह एक कंप्यूटर टर्मिनल है।'
```

Use a clear speech reference (≥ 3 seconds). **Language is inferred from the uploaded audio** via Whisper (e.g. Hindi → `hi`, English → `en`). Pass `language_code` only to override detection.

Response (`202 Accepted`):

```json
{ "task_id": "<uuid>", "status": "accepted" }
```

### Poll task status

```bash
curl 'http://localhost:8000/v1/status/<task_id>'
```

On success, `output_file_path` points to the reconstructed WAV under `output/`.

### Reference audio

- Real speech (not music-only or HTML saved as `.wav`)
- At least **3 seconds** for reliable XTTS cloning
- Formats: `.wav`, `.flac`, `.mp3`, `.ogg`, `.m4a`, `.aac`
- **Language** is detected from this file (Whisper `tiny`); `language_code` in the API only overrides it

## Project layout

```
src/
├── api/main.py              # FastAPI application
├── core/
│   ├── extractor/           # Acoustic feature extraction
│   ├── language_detection/  # Whisper language ID from reference audio
│   ├── schemas/             # Pydantic data contracts
│   └── synthesizer/         # XTTS voice cloning + contextual DSP
└── workers/tasks.py         # Celery application and reconstruction task
```

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `CELERY_BROKER_URL` | `redis://localhost:6379/0` | Message broker |
| `CELERY_RESULT_BACKEND` | same as broker | Task results |
| `CELERY_WORKER_POOL` | `solo` (macOS) / `prefork` (Linux) | Worker pool |
| `AUDIO_DETOKENIZER_UPLOAD_DIR` | `uploads` | Saved uploads |
| `AUDIO_DETOKENIZER_OUTPUT_DIR` | `output` | Reconstruction WAV output |
| `AUDIO_DETOKENIZER_MAX_UPLOAD_BYTES` | `52428800` | Max upload size (50 MB) |
| `COQUI_TOS_AGREED` | — | Set to `1` after accepting CPML terms |
| `VOICE_CLONING_DEVICE` | `cpu` | `cpu` or `cuda` |
| `VOICE_CLONING_LANGUAGE` | `en` | Fallback when audio detection and text inference both fail |
| `WHISPER_MODEL_SIZE` | `tiny` | Whisper model for reference-audio language detection |
| `WHISPER_DEVICE` | `cpu` | Device for Whisper (`cpu` or `cuda`) |
| `VOICE_CLONING_MODEL_NAME` | `tts_models/multilingual/multi-dataset/xtts_v2` | Coqui model id |

## License note

Voice cloning uses [Coqui XTTS v2](https://github.com/coqui-ai/TTS) under the [CPML](https://coqui.ai/cpml) for non-commercial use. Commercial deployment requires a Coqui commercial license.
