"""Local speech synthesis for MARK 2.

Uzbek uses Meta MMS-TTS (Cyrillic input); English and Korean use native macOS
voices or eSpeak NG on Linux. No text is sent to OpenAI by this module.
"""
import array
import re
import shutil
import subprocess
import threading
import wave
from pathlib import Path

MAX_TTS_CHARACTERS = 1400
MODEL_ID = "facebook/mms-tts-uzb-script_cyrillic"
MODEL_CACHE = Path(__file__).resolve().parent / "models" / "tts-cache"

_model = None
_tokenizer = None
_model_lock = threading.Lock()

_UZBEK_DIGRAPHS = (
    ("o'", "ў"),
    ("g'", "ғ"),
    ("sh", "ш"),
    ("ch", "ч"),
    ("ng", "нг"),
    ("yo", "ё"),
    ("yu", "ю"),
    ("ya", "я"),
    ("ye", "е"),
)
_UZBEK_LETTERS = {
    "a": "а", "b": "б", "d": "д", "e": "е", "f": "ф",
    "g": "г", "h": "ҳ", "i": "и", "j": "ж", "k": "к",
    "l": "л", "m": "м", "n": "н", "o": "о", "p": "п",
    "q": "қ", "r": "р", "s": "с", "t": "т", "u": "у",
    "v": "в", "x": "х", "y": "й", "z": "з",
}
_APOSTROPHES = str.maketrans({
    "ʻ": "'", "ʼ": "'", "’": "'", "‘": "'", "´": "'",
})


def _match_case(source: str, target: str) -> str:
    if source.isupper():
        return target.upper()
    if source[:1].isupper():
        return target[:1].upper() + target[1:]
    return target


def uzbek_latin_to_cyrillic(text: str) -> str:
    """Convert common Uzbek Latin spellings to the MMS Cyrillic script."""
    normalized = text.translate(_APOSTROPHES)
    result = []
    index = 0

    while index < len(normalized):
        matched = False
        for latin, cyrillic in _UZBEK_DIGRAPHS:
            source = normalized[index:index + len(latin)]
            if source.lower() == latin:
                result.append(_match_case(source, cyrillic))
                index += len(latin)
                matched = True
                break
        if matched:
            continue

        char = normalized[index]
        if char == "'":
            index += 1
            continue

        mapped = _UZBEK_LETTERS.get(char.lower())
        result.append(_match_case(char, mapped) if mapped else char)
        index += 1

    return "".join(result)


def clean_speech_text(text: str) -> str:
    """Remove common Markdown and links before reading an answer aloud."""
    fence = chr(96) * 3
    cleaned = re.sub(fence + r".*?" + fence, " ", text, flags=re.DOTALL)
    cleaned = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"https?://\S+", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(?m)^\s*[-*#>|]+\s*", "", cleaned)
    cleaned = re.sub(r"[*_~]", "", cleaned).replace(chr(96), "")
    return re.sub(r"\s+", " ", cleaned).strip()


def _load_uzbek_model():
    global _model, _tokenizer

    if _model is not None and _tokenizer is not None:
        return _model, _tokenizer

    from transformers import AutoModelForTextToWaveform, AutoTokenizer

    MODEL_CACHE.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        cache_dir=str(MODEL_CACHE),
    )
    model = AutoModelForTextToWaveform.from_pretrained(
        MODEL_ID,
        cache_dir=str(MODEL_CACHE),
        use_safetensors=True,
    )
    model.eval()
    _tokenizer = tokenizer
    _model = model
    return _model, _tokenizer


def _write_uzbek_wav(text: str, output_path: Path) -> None:
    import torch

    with _model_lock:
        model, tokenizer = _load_uzbek_model()
        tokens = tokenizer(uzbek_latin_to_cyrillic(text), return_tensors="pt")
        with torch.inference_mode():
            output = model(**tokens)
        waveform = output.waveform.squeeze().detach().cpu().tolist()
        sample_rate = int(getattr(model.config, "sampling_rate", 16000))

    pcm = array.array(
        "h",
        (
            max(-32768, min(32767, round(float(sample) * 32767)))
            for sample in waveform
        ),
    )
    with wave.open(str(output_path), "wb") as audio_file:
        audio_file.setnchannels(1)
        audio_file.setsampwidth(2)
        audio_file.setframerate(sample_rate)
        audio_file.writeframes(pcm.tobytes())


def synthesize_voice(text: str, language: str, output_dir: str | Path) -> Path:
    """Create an OGG/Opus voice note locally and return its path."""
    cleaned = clean_speech_text(text)
    if not cleaned:
        raise ValueError("No speakable text")
    if len(cleaned) > MAX_TTS_CHARACTERS:
        raise ValueError("Text is too long for voice synthesis")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError("ffmpeg")

    work_dir = Path(output_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    wav_path = work_dir / "voice.wav"
    aiff_path = work_dir / "voice.aiff"
    source_path = wav_path

    if language == "uz":
        _write_uzbek_wav(cleaned, wav_path)
    elif language in {"en", "ko"}:
        say = shutil.which("say")
        if say is not None:
            voice = "Samantha" if language == "en" else "Yuna"
            subprocess.run(
                [say, "-v", voice, "-o", str(aiff_path), cleaned],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=180,
            )
            source_path = aiff_path
        else:
            espeak = shutil.which("espeak-ng")
            if espeak is None:
                raise FileNotFoundError("say or espeak-ng")
            voice = "en-us" if language == "en" else "ko"
            subprocess.run(
                [espeak, "-v", voice, "-w", str(wav_path), cleaned],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=180,
            )
    else:
        raise ValueError("Unsupported speech language")

    ogg_path = work_dir / "voice.ogg"
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source_path),
            "-ac",
            "1",
            "-c:a",
            "libopus",
            "-b:a",
            "32k",
            "-application",
            "voip",
            "-f",
            "ogg",
            str(ogg_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=180,
    )
    if not ogg_path.is_file() or ogg_path.stat().st_size == 0:
        raise RuntimeError("Voice conversion failed")
    return ogg_path