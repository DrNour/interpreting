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
