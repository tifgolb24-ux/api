# BisaGym API

Python 3.13 FastAPI backend for branch-scoped membership and local RGB biometric access control.

## Run locally

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m app.download_models
alembic upgrade head
python -m app.seed
uvicorn app.main:app --reload
```

SQLite is the local default. Set `DATABASE_URL=postgresql+psycopg://...` for PostgreSQL.
Production must use a persistent database; failed database connections stop API startup instead of
silently switching to a local SQLite database.
On Railway, set `APP_ENV=production` and connect the API service's `DATABASE_URL` to its Railway
MySQL service. The Laravel website has a separate Hostinger database configured with Laravel's
`DB_*` variables.
API documentation is available at `/docs`. The demo password for all staff accounts is
`GymDemo123!`; change all secrets before production use.

Local development defaults to `FACE_ENGINE=opencv_sface`, using the checked-in YuNet, SFace, and
MiniFASNet ONNX files under `runtime-models/`. Startup verifies configured paths and SHA-256 hashes.
`GET /health/model` reports the loaded model metadata, and readiness returns HTTP 503 when the
engine cannot be initialized. SFace matching defaults to a conservative cosine threshold of
`0.50` and should still be calibrated using representative, consented local data.

Face scans also use MiniFASNetV2 presentation-attack detection and ask the person to move their
head while eight webcam or ESP32-CAM frames are captured. A photo/screen prediction or missing
head movement denies check-in. This is a risk-reduction measure, not a guarantee against every
spoof or replay; validate thresholds using the installed camera and real operating conditions.
The ONNX model is a conversion of
[Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) from the
[ONNX conversion project](https://github.com/QingHeYang/Silent-Face-Anti-Spoofing-onnx), distributed
under Apache-2.0. Its license is included at `licenses/MiniFASNet-Apache-2.0.txt`.

Real enrollment sample requests use a raw `image/jpeg` or `image/png` body and a `pose_type`
query parameter. Real kiosk check-ins use the same raw body plus `X-Kiosk-Session` and
`Idempotency-Key` headers; device authentication headers remain required. Images are decoded in
memory and are never persisted. Temporary enrollment embeddings are cleared after profile
creation. For OpenCV recognition, MiniFASNet PAD runs independently of `LIVENESS_MODE`; YuNet and
SFace alone do not provide presentation-attack detection.

Demo logins: `superadmin@gym.local`, `admin@gym.local`, and `reception@gym.local`.
The seeded kiosk uses code `KIOSK-001` and the configured `DEVICE_SHARED_SECRET`.

Set `FACE_ENGINE=mock` and `LIVENESS_MODE=active_challenge` only for deterministic demo/testing.
Mock check-in tags include `member-demo-active`, `member-demo-expired`,
`member-demo-suspended`, `unknown`, `spoof`, `no-face`, `multiple-faces`, and
`low-confidence:member-demo-active`.

## Commands

```powershell
pytest
ruff check .
python -m app.download_models
alembic upgrade head
python -m app.seed
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Reset the seeded API superadmin password

When the seeded superadmin password is unknown, open a shell in the deployed API service
and run:

```sh
python -m app.reset_superadmin_password
```

The command prompts for a new password without echoing it, updates the existing
`superadmin@gym.local` account, and revokes its active sessions. It refuses to run against
SQLite, so run it in the API service where the production database is configured. Do not
put the password in source code or share it in chat.

Production requires TLS termination, strong unique secrets, calibrated thresholds, shared rate
limiting for multiple workers, encrypted database backups, appropriate biometric consent and
retention controls, and a separately evaluated PAD solution when liveness is required. The mock
engine is deterministic and must not be enabled for real access control.
