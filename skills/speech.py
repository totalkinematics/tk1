"""Voice in and out through the USB speakerphone. Both directions shell out to small local programs.

`say` uses Piper if a voice model is installed, else espeak-ng. `listen` records with arecord and
transcribes with whisper.cpp. Install notes are in docs/software.md.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path

PIPER_VOICE = Path.home() / ".local/share/piper/en_US-lessac-medium.onnx"
WHISPER_MODEL = Path.home() / ".local/share/whisper/ggml-base.en.bin"


def say(text: str) -> str:
    """Speak `text`. Returns the name of the engine used."""
    if shutil.which("piper") and shutil.which("aplay") and PIPER_VOICE.exists():  # piper writes a WAV for aplay
        with tempfile.NamedTemporaryFile(suffix=".wav") as wav:
            subprocess.run(
                ["piper", "--model", str(PIPER_VOICE), "--output_file", wav.name],
                input=text.encode(),
                check=True,
                timeout=30,
            )
            subprocess.run(["aplay", "-q", wav.name], check=True, timeout=60)
        return "piper"
    if shutil.which("espeak-ng"):
        # On stdin, never as an argument: text starting with '-' would be read as an option (F8)
        subprocess.run(["espeak-ng", "--stdin"], input=text.encode(), check=True, timeout=60)
        return "espeak-ng"
    raise RuntimeError("no speech engine found. Install piper or espeak-ng.")


def listen(seconds: float = 5.0) -> str:
    """Record from the default microphone for `seconds` and return the transcript."""
    if not math.isfinite(seconds):  # min/max would pass NaN straight through
        raise ValueError("seconds is not a finite number")
    seconds = min(max(seconds, 1.0), 15.0)
    whisper = shutil.which("whisper-cli") or shutil.which("whisper-cpp")
    if not (shutil.which("arecord") and whisper and WHISPER_MODEL.exists()):
        raise RuntimeError("listening needs arecord, whisper.cpp and its base.en model")
    with tempfile.NamedTemporaryFile(suffix=".wav") as wav:
        subprocess.run(
            ["arecord", "-q", "-f", "S16_LE", "-r", "16000", "-c", "1", "-d", str(round(seconds)), wav.name],
            check=True,
            timeout=seconds + 5,
        )
        result = subprocess.run(
            [whisper, "-m", str(WHISPER_MODEL), "-f", wav.name, "-nt", "-np"],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
    return result.stdout.strip()
