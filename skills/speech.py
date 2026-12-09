"""Voice in and out through the USB speakerphone. Both directions shell out to small local programs.

`say` uses Piper if a voice model is installed, else espeak-ng. `listen` records with arecord and
transcribes with whisper.cpp. Install notes are in docs/software.md.
"""

from __future__ import annotations

import math
import os
import shutil
import signal
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

PIPER_VOICE = Path.home() / ".local/share/piper/en_US-lessac-medium.onnx"
WHISPER_MODEL = Path.home() / ".local/share/whisper/ggml-base.en.bin"
SAY_MAX = 800
"""Characters say takes: speech is given 60 s, and at espeak-ng's 175 words a minute, about 15 characters a second, 900
characters fill it. Checked here, not only in the MCP tool's schema, so no caller runs into the timeout (Neon re-check
2026-12-02, tk1-skills-3 F5)."""

_audio_lock = threading.Lock()
"""Serializes speaker playback and microphone capture so concurrent say/listen calls do not clash on ALSA or record
the robot's own speech (Deep W2 MAJOR-5)."""


def _stderr_snippet(raw: bytes | str | None) -> str:
    if not raw:
        return ""
    text = raw.decode(errors="replace") if isinstance(raw, bytes) else raw
    return text.strip()[-300:]


def _kill_group(proc: subprocess.Popen[Any]) -> None:
    """Kill the entire session process group so grandchild audio helpers never stay orphaned on timeout or interrupt."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass


def _run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
    """Run a speech subprocess in its own process group and surface captured stderr cleanly on failure or timeout
    (Audit 2026-12-07, OPUS-6, Deep W2 MAJOR-5)."""
    popen_kwargs = dict(kwargs)
    stdin_data = popen_kwargs.pop("input", None)
    timeout = popen_kwargs.pop("timeout", None)
    if popen_kwargs.pop("capture_output", False):
        popen_kwargs.setdefault("stdout", subprocess.PIPE)
        popen_kwargs.setdefault("stderr", subprocess.PIPE)
    if stdin_data is not None:
        popen_kwargs.setdefault("stdin", subprocess.PIPE)
    popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **popen_kwargs)
    try:
        out, err = proc.communicate(input=stdin_data, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        _kill_group(proc)
        try:
            _, err_after = proc.communicate(timeout=1.0)
        except (subprocess.TimeoutExpired, OSError):
            err_after = error.stderr
            try:
                proc.wait(timeout=1.0)
            except (subprocess.TimeoutExpired, OSError):
                pass
        detail = _stderr_snippet(err_after or error.stderr)
        prog = Path(cmd[0]).name
        msg = f"{prog} timed out after {error.timeout} s: {detail}" if detail else f"{prog} timed out after {error.timeout} s"
        raise RuntimeError(msg) from error
    except BaseException:
        _kill_group(proc)
        try:
            proc.wait(timeout=1.0)
        except (subprocess.TimeoutExpired, OSError):
            pass
        raise
    if proc.returncode != 0:
        detail = _stderr_snippet(err)
        prog = Path(cmd[0]).name
        msg = f"{prog} failed (exit {proc.returncode}): {detail}" if detail else f"{prog} failed (exit {proc.returncode})"
        raise RuntimeError(msg)
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def _piper_voice_ready() -> bool:
    return PIPER_VOICE.exists() and Path(f"{PIPER_VOICE}.json").exists()


def say(text: str) -> str:
    """Speak `text`. Returns the name of the engine used."""
    if len(text) > SAY_MAX:
        raise ValueError(f"{len(text)} characters is more than say speaks within its time: at most {SAY_MAX}")
    with _audio_lock:
        if shutil.which("piper") and shutil.which("aplay") and _piper_voice_ready():  # piper writes a WAV for aplay
            with tempfile.NamedTemporaryFile(suffix=".wav") as wav:
                _run(
                    ["piper", "--model", str(PIPER_VOICE), "--output_file", wav.name],
                    input=text.encode(),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    timeout=30,
                )
                _run(["aplay", "-q", wav.name], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=60)
            return "piper"
        if shutil.which("espeak-ng"):
            # On stdin, never as an argument: text starting with '-' would be read as an option (F8)
            _run(
                ["espeak-ng", "--stdin"],
                input=text.encode(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=60,
            )
            return "espeak-ng"
        raise RuntimeError("no speech engine found. Install piper or espeak-ng.")


def listen(seconds: float = 5.0) -> str:
    """Record from the default microphone for `seconds` and return the transcript."""
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise ValueError("seconds is not a finite number")
    try:
        seconds = float(seconds)
    except OverflowError as error:
        raise ValueError("seconds is not a finite number") from error
    if not math.isfinite(seconds):  # min/max would pass NaN straight through
        raise ValueError("seconds is not a finite number")
    seconds = min(max(seconds, 1.0), 15.0)
    with _audio_lock:
        whisper = shutil.which("whisper-cli") or shutil.which("whisper-cpp")
        if not (shutil.which("arecord") and whisper and WHISPER_MODEL.exists()):
            raise RuntimeError("listening needs arecord, whisper.cpp and its base.en model")
        with tempfile.NamedTemporaryFile(suffix=".wav") as wav:
            _run(
                ["arecord", "-q", "-f", "S16_LE", "-r", "16000", "-c", "1", "-d", str(round(seconds)), wav.name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=seconds + 5,
            )
            result = _run(
                [whisper, "-m", str(WHISPER_MODEL), "-f", wav.name, "-nt", "-np"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
        return result.stdout.strip()
