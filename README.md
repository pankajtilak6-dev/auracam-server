# AuraCam AI Server

Python backend for the **AuraCam** mobile photography app. Runs on your laptop and communicates with the phone over local WiFi.

## What it does

| Feature | How |
|---|---|
| **Pose wireframe overlays** | Downloads reference photos → MediaPipe Selfie Segmentation → Canny edge detection → transparent PNG wireframes |
| **Real-time pose coaching** | Phone streams camera frames over WebSocket → Gemini 2.0 Flash Vision → concise coaching tips sent back instantly |

## Prerequisites

- **Python 3.10+**
- A free **Gemini API key** from [Google AI Studio](https://aistudio.google.com) (for real-time coaching)

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Open `.env` and paste your Gemini API key:

```
GEMINI_API_KEY=AIza...
SERVER_PORT=8765
```

> **Note:** The server works without a Gemini key — wireframes will still be generated, but real-time coaching will be disabled.

### 3. Run the server

```bash
python main.py
```

The server will print your local IP address:

```
============================================================
  🎯  AuraCam AI Server is running!
  📡  Local address:  http://192.168.1.42:8765
  🔌  WebSocket:      ws://192.168.1.42:8765/ws

  Enter the IP address above in the AuraCam app settings.
============================================================
```

### 4. Connect from the app

Enter the displayed IP address in the AuraCam app's server settings. Make sure your phone and laptop are on the **same WiFi network**.

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check — `{"status": "ok", "wireframes_ready": true}` |
| `GET` | `/poses` | List all pose IDs and wireframe generation status |
| `GET` | `/wireframe/{pose_id}` | Download the wireframe overlay PNG |
| `WS` | `/ws` | WebSocket for real-time camera frame → coaching tip |

## Project Structure

```
ai_server/
├── main.py                 # FastAPI application & entry point
├── wireframe_generator.py  # MediaPipe + OpenCV wireframe pipeline
├── gemini_coach.py         # Gemini Vision coaching integration
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── .env                    # Your local config (git-ignored)
└── wireframe_cache/        # Generated wireframe PNGs (auto-created)
```
