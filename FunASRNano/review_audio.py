"""Serve the same PCM time base used by recognition instead of approximate MP3 seeks."""

from hashlib import sha256
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
import wave

from FunASRNano.audio import convert_to_wav
from FunASRNano.review_io import replace_with_retry


_CACHE_LOCK = Lock()
LOGGER = logging.getLogger(__name__)


def prepare_review_audio(source: Path, cache_dir: Path, ffmpeg_bin: str = "ffmpeg") -> Path:
    source = source.resolve()
    stamp = source.stat()
    key = sha256(f"{source}|{stamp.st_size}|{stamp.st_mtime_ns}|16000|mono|pcm-v1".encode("utf-8")).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{key}.wav"
    with _CACHE_LOCK:
        if target.is_file():
            try:
                with wave.open(str(target), "rb") as audio:
                    if audio.getframerate() == 16000 and audio.getnchannels() == 1 and audio.getnframes() > 0:
                        return target
            except (EOFError, wave.Error):
                pass
        temporary = None
        try:
            with NamedTemporaryFile(suffix=".wav", dir=cache_dir, delete=False) as stream:
                temporary = Path(stream.name)
            LOGGER.info("准备与识别时间轴一致的审核音频，仅解码，不进行语音识别：%s", source.name)
            convert_to_wav(source, temporary, ffmpeg_bin=ffmpeg_bin)
            replace_with_retry(temporary, target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return target
