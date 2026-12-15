import json
import queue
import re
import time

import numpy as np
import requests
import streamlit as st
from faster_whisper import WhisperModel
from streamlit_webrtc import AudioProcessorBase, WebRtcMode, webrtc_streamer
import av


st.set_page_config(page_title="AI Interpreter", page_icon="🎙️", layout="wide")
st.title("🎙️ Local AI Interpreter")
st.caption("Near-simultaneous Arabic ↔ English interpretation with local Whisper and Ollama")

if "turns" not in st.session_state:
    st.session_state.turns = []
if "support_notes" not in st.session_state:
    st.session_state.support_notes = {
        "dates": [],
        "names": [],
        "numbers": [],
        "terms": [],
        "key_points": [],
    }

class AudioProcessor(AudioProcessorBase):
    def __init__(self):
        self.samples = queue.Queue(maxsize=200)
        self.resampler = av.AudioResampler(
            format="s16",
            layout="mono",
            rate=16000,
        )

    def recv(self, frame):
        converted = self.resampler.resample(frame)
        if not isinstance(converted, list):
            converted = [converted]

        for output_frame in converted:
            audio = output_frame.to_ndarray()
            if audio.ndim > 1:
                audio = audio.mean(axis=0)
            samples = audio.astype(np.float32).reshape(-1) / 32768.0
            try:
                self.samples.put_nowait(samples)
            except queue.Full:
                try:
                    self.samples.get_nowait()
                    self.samples.put_nowait(samples)
                except queue.Empty:
                    pass

        return frame


@st.cache_resource
def load_whisper(model_size):
    return WhisperModel(model_size, device="cpu", compute_type="int8")


def transcribe(audio, model_size, source_language):
    model = load_whisper(model_size)
    segments, _ = model.transcribe(
        audio,
        language=source_language,
        beam_size=1,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    return " ".join(segment.text.strip() for segment in segments).strip()


def ollama_chat(messages, model, ollama_url, temperature=0.2):
    """Call Ollama through OpenAI compatibility, then fall back to native API."""
    base = ollama_url.rstrip("/")
    openai_base = base[:-3] if base.endswith("/v1") else base

    openai_response = requests.post(
        f"{base}/chat/completions",
        headers={"Content-Type": "application/json"},
        json={
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        },
        timeout=120,
    )
    if openai_response.ok:
        try:
            return openai_response.json()["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Ollama returned no usable OpenAI-compatible response.") from exc

    native_response = requests.post(
        f"{openai_base}/api/chat",
        headers={"Content-Type": "application/json"},
        json={
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        },
        timeout=120,
    )
    native_response.raise_for_status()
    try:
        return native_response.json()["message"]["content"].strip()
    except (KeyError, TypeError) as exc:
        raise ValueError("Ollama returned no usable native response.") from exc


def interpret(text, direction, model, ollama_url, context):
    prompt = f"""You are a professional simultaneous conference interpreter.

Interpret only the NEW UTTERANCE from {direction}.
Use previous context only to resolve pronouns and maintain continuity.
Interpret idioms and figurative language by meaning, not word-for-word.
Preserve names, numbers, modality, certainty, and the speaker's intent.
Do not add information. Return only the natural spoken interpretation.

PREVIOUS CONTEXT:
{context or "None"}

NEW UTTERANCE:
{text}"""

    return ollama_chat(
        [
            {
                "role": "system",
                "content": "You are a precise professional interpreter.",
            },
            {"role": "user", "content": prompt},
        ],
        model,
        ollama_url,
        temperature=0.2,
    )


def quick_support_notes(text):
    """Extract low-cost factual cues without another model request."""
    dates = re.findall(
        r"\b(?:\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|\d{4}|"
        r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
        r"\s+\d{1,2}(?:,\s*\d{4})?)\b",
        text,
        flags=re.IGNORECASE,
    )
    numbers = re.findall(r"(?<![A-Za-z])[-+]?\d+(?:[.,]\d+)?%?", text)
    english_names = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", text)
    arabic_names = re.findall(
        r"(?:السيد|السيدة|الدكتور|الدكتورة|الأستاذ|الرئيس|الشيخ)\s+[^،.!؟]+",
        text,
    )
    return {
        "dates": list(dict.fromkeys(dates)),
        "names": list(dict.fromkeys(english_names + arabic_names)),
        "numbers": list(dict.fromkeys(numbers)),
        "terms": [],
        "key_points": [],
    }


def extract_support_notes(text, model, ollama_url):
    """Extract factual interpreter aids without changing the spoken interpretation."""
    prompt = f"""Extract interpreter support information from this utterance.
Do not infer or invent facts. Return valid JSON only with exactly these keys:
{{
  "dates": [],
  "names": [],
  "numbers": [],
  "terms": [],
  "key_points": []
}}
Include only information explicitly present in the utterance. Keep names,
dates, numbers, and terms exactly as spoken when possible. Key points should
be short factual phrases.

UTTERANCE:
{text}"""
    response = requests.post(
        f"{ollama_url.rstrip('/')}/chat/completions",
        headers={"Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a precise interpreter aide."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "stream": False,
        },
        timeout=120,
    )
    response.raise_for_status()
    raw = response.json()["choices"][0]["message"]["content"].strip()
    parsed = json.loads(raw)
    keys = ("dates", "names", "numbers", "terms", "key_points")
    return {key: [str(item) for item in parsed.get(key, [])] for key in keys}


def merge_support_notes(existing, new):
    for key in existing:
        for item in new.get(key, []):
            if item and item not in existing[key]:
                existing[key].append(item)
    return existing

with st.sidebar:
    st.header("Local settings")
    direction = st.radio(
        "Direction",
        ["Arabic → English", "English → Arabic"],
    )
    whisper_size = st.selectbox(
        "Whisper model",
        ["tiny", "base", "small"],
        index=1,
        help="Use base or tiny for lower latency on CPU.",
    )
    ollama_model = st.text_input("Ollama model", "llama3.1:8b")
    ollama_url = st.text_input("Ollama URL", "http://127.0.0.1:11434/v1")
    mode = st.radio(
        "Mode",
        ["Interpretation", "Interpreter support"],
        help="Only one mode is active at a time.",
    )
    support_mode = mode == "Interpreter support"
    chunk_seconds = st.slider("Audio chunk length (seconds)", 1.0, 5.0, 2.5, 0.5)
    context_turns = st.slider("Context turns", 0, 6, 3)

    if st.button("Clear interpretation log"):
        st.session_state.turns = []
        st.session_state.support_notes = {
            "dates": [], "names": [], "numbers": [], "terms": [], "key_points": []
        }
        st.rerun()

source_language = "ar" if direction.startswith("Arabic") else "en"

st.info(
    "Start the microphone below. The app processes short chunks while you speak. "
    "For best results, speak in complete phrases and keep Ollama running locally."
)

ctx = webrtc_streamer(
    key="local-interpreter",
    mode=WebRtcMode.SENDONLY,
    audio_processor_factory=AudioProcessor,
    media_stream_constraints={"audio": True, "video": False},
    async_processing=True,
)

if ctx.state.playing and ctx.audio_processor:
    st.success("Listening and interpreting locally…")
    live_text = st.empty()
    support_panel = st.empty()
    pending_audio = np.empty(0, dtype=np.float32)
    required_samples = int(chunk_seconds * 16000)

    while ctx.state.playing:
        received = False
        while True:
            try:
                pending_audio = np.concatenate(
                    (pending_audio, ctx.audio_processor.samples.get_nowait())
                )
                received = True
            except queue.Empty:
                break

        if len(pending_audio) >= required_samples:
            audio_chunk = pending_audio[:required_samples]
            pending_audio = pending_audio[required_samples:]

            try:
                transcript = transcribe(audio_chunk, whisper_size, source_language)
                if transcript:
                    if support_mode:
                        st.session_state.support_notes = merge_support_notes(
                            st.session_state.support_notes, quick_support_notes(transcript)
                        )
                        support_panel.info(
                            "Interpreter support\n\n"
                            + json.dumps(st.session_state.support_notes, ensure_ascii=False, indent=2)
                        )
                        live_text.markdown(
                            f"**Detected utterance:** {transcript}\n\n"
                            "Interpretation is paused while Interpreter support mode is active."
                        )
                    else:
                        context = "\n".join(
                            f"Source: {turn['source']} | Interpretation: {turn['target']}"
                            for turn in st.session_state.turns[-context_turns:]
                        )
                        result = interpret(
                            transcript,
                            direction,
                            ollama_model,
                            ollama_url,
                            context,
                        )
                        st.session_state.turns.append(
                            {"source": transcript, "target": result}
                        )
                        live_text.markdown(
                            f"**Transcript:** {transcript}\n\n"
                            f"**Interpretation:** {result}"
                        )
            except Exception as exc:
                live_text.error(f"Local interpretation error: {exc}")

        if not received:
            time.sleep(0.05)

st.divider()
if support_mode:
    st.subheader("Interpreter support board")
    st.caption(
        "Local AI-extracted prompts for dates, names, numbers, terms, and key points. "
        "Verify them before relying on them."
    )
    st.json(st.session_state.support_notes)

st.subheader("Interpretation log")
if st.session_state.turns:
    for index, turn in enumerate(st.session_state.turns, start=1):
        with st.container(border=True):
            st.caption(f"Turn {index}")
            st.markdown(f"**Source:** {turn['source']}")
            st.markdown(f"**Interpretation:** {turn['target']}")
else:
    st.caption("No interpretation turns yet.")
