# Local AI Interpreter

A standalone near-simultaneous Arabic–English interpreter using:

- Streamlit and WebRTC microphone capture
- Faster-Whisper for local speech recognition
- Ollama for local interpretation
- No OpenAI API key or cloud service

## Run locally

Install Ollama and download a model:

```bash
ollama serve
ollama pull qwen2.5:14b
```

Create the Python environment and install dependencies:

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Open the local Streamlit URL and allow microphone access.

This is near-simultaneous chunked interpretation. It processes short audio windows rather than producing a word-by-word simultaneous stream.


## Real-life audio routing

The app only receives audio from the browser's selected microphone.

- **In-person interpreting:** use a USB boundary microphone or a close microphone positioned near the speaker.
- **Online interpreting:** route the meeting audio to a virtual recording device such as VB-CABLE or Voicemeeter, and select that device as the browser microphone. Route the same meeting audio to the interpreter's headphones as well.
- The app cannot hear audio that exists only inside the interpreter's headphones unless that signal is routed into the browser microphone.

## Detection and support modes

The app uses voice-energy detection and ends a phrase after configurable silence. It has two mutually exclusive modes:

- **Interpretation:** transcribes completed phrases and sends them to local Ollama.
- **Interpreter support:** transcribes completed phrases and quickly extracts dates, names, and numbers without an additional AI call.

Use the manual cue box for information that should remain visible during the assignment.
