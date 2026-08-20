# SchoolMaster Face AI Service — Deployment Guide

## What was fixed from the original upload

1. **Folder structure.** `app.py` imports `api.health`, `services.face_service`, etc.
   Those need to be real subfolders (`api/`, `services/`) with `__init__.py`
   files, not flat files. Fixed below.
2. **`.env` wasn't being loaded.** It was named `_env`. `python-dotenv` only
   auto-loads a file literally named `.env`. Renamed.
3. **Insecure default API key.** The code used to fall back to a hardcoded
   placeholder key if `.env` failed to load — meaning it was *silently*
   using a public, guessable key. Now the service refuses to start if
   `API_KEY` isn't set, and a real random key has been generated for you
   in `.env`.
4. **Model loaded 4 times.** Each router file (`health.py`, `extract.py`,
   `enroll.py`, `recognize.py`) created its own `FaceService()`, which
   loads the whole face model into memory separately — 4x the RAM and
   4x the startup time. Now there's one shared instance.
5. **Dev server settings in production.** `reload=True` and multiple
   workers are dev-only / dangerous with an in-memory ML model. Turned
   off for production.
6. **CPU vs GPU.** Your `requirements.txt` has `onnxruntime` (CPU-only),
   but the code was requesting GPU (`ctx_id=0`). Set to CPU (`ctx_id=-1`)
   by default — configurable in `.env` if you do have an NVIDIA GPU with
   `onnxruntime-gpu` installed.

## Folder layout (final)

```
face-ai/
├── app.py
├── config.py
├── requirements.txt
├── start.bat
├── .env                  <- your real secrets (do NOT commit this)
├── .env.example          <- template for reference
├── .gitignore
├── api/
│   ├── __init__.py
│   ├── health.py
│   ├── extract.py
│   ├── enroll.py
│   └── recognize.py
└── services/
    ├── __init__.py
    └── face_service.py
```

## Deploy on your XAMPP machine (matches `start.bat`)

1. Copy this entire `face-ai` folder to `C:\xampp\htdocs\face-ai`
   (overwrite the old one).

2. Open Command Prompt in that folder and create a virtual environment:
   ```
   cd C:\xampp\htdocs\face-ai
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. First run will download the `buffalo_l` model (~300MB) — this
   **requires internet access** on that machine, one time only. It's
   cached locally after that (under `~/.insightface`).

4. Start the service:
   ```
   start.bat
   ```
   or manually: `venv\Scripts\activate && python app.py`

5. Verify it's alive:
   ```
   curl http://127.0.0.1:8000/api/health
   ```
   Expect: `{"status":"healthy","message":"Healthy","version":"1.0.0"}`

   First request after startup may take a few seconds while the model
   finishes loading.

## Your API key

A random key was generated in `.env` (`API_KEY=...`). **Copy that exact
value into your PHP config** — every request from PHP must send it as
an `X-API-Key` header, or the service returns `401 Invalid API key`.

Keep `.env` out of version control (already in `.gitignore`).

## Calling it from PHP

```php
<?php
$apiKey = "PASTE_THE_SAME_KEY_FROM_.env_HERE";
$baseUrl = "http://127.0.0.1:8000/api";

function callFaceApi($url, $apiKey, $fields) {
    $ch = curl_init($url);
    curl_setopt($ch, CURLOPT_POST, true);
    curl_setopt($ch, CURLOPT_RETURNTRANSFER, true);
    curl_setopt($ch, CURLOPT_HTTPHEADER, ["X-API-Key: $apiKey"]);
    curl_setopt($ch, CURLOPT_POSTFIELDS, $fields);
    $response = curl_exec($ch);
    $httpCode = curl_getinfo($ch, CURLINFO_HTTP_CODE);
    curl_close($ch);
    return [$httpCode, json_decode($response, true)];
}

// Enrollment example (register a new student, needs 3-10 photos)
$fields = [
    'files[]' => new CURLFile('/path/to/photo1.jpg'),
    'files[]' => new CURLFile('/path/to/photo2.jpg'),
    'files[]' => new CURLFile('/path/to/photo3.jpg'),
];
[$code, $result] = callFaceApi("$baseUrl/enroll", $apiKey, $fields);
// $result['embedding'] -> store this (e.g. as JSON) against the student record

// Recognition example (attendance check-in)
$fields = [
    'image' => new CURLFile('/path/to/captured.jpg'),
    'embeddings' => json_encode($storedEmbeddingsFromDatabase),
];
[$code, $result] = callFaceApi("$baseUrl/recognize", $apiKey, $fields);
// $result['student_id'], $result['confidence']
```

Note: PHP's `CURLFile` with a repeated `files[]` key as shown above only
keeps the last file in some PHP versions — for multiple files, build the
array with unique keys or use `CURLStringFile`/multi-part manually if you
hit issues with only one photo being received.

## Before you go live — things to double check

- **`CONFIDENCE_THRESHOLD=0.85`** in `.env` — test this against your
  actual camera/lighting conditions. Too high = real students get
  rejected; too low = false positive matches between students.
- **CORS is currently wide open** (`allow_origins=["*"]`) in `app.py`.
  This only matters if a browser calls this API directly with
  JavaScript. If only your PHP backend calls it (server-to-server, as
  the example above does), CORS is irrelevant and the API key is your
  real security boundary. If you *do* have browser JS calling it
  directly, restrict `allow_origins` to your actual domain.
- **No HTTPS.** Fine for `127.0.0.1` (same machine as PHP). If PHP and
  this service run on separate machines, put this behind a reverse
  proxy (nginx/IIS) with TLS, or at minimum restrict it to a private
  network — don't expose port 8000 to the public internet as-is.
- **GPU:** if the machine has an NVIDIA GPU and you want it used, install
  `onnxruntime-gpu` instead of `onnxruntime` in `requirements.txt` and
  set `CTX_ID=0` in `.env`.


---
title: Face Recognition API
emoji: 🧠
colorFrom: yellow
colorTo: blue
sdk: docker
app_port: 7860
---

# Face Recognition API - SchoolMaster

FastAPI application running InsightFace buffalo_l for face recognition.

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check |
| `/api/extract` | POST | Extract face embedding from image |
| `/api/enroll` | POST | Enroll a student |
| `/api/recognize` | POST | Recognize a face |

## API Key
