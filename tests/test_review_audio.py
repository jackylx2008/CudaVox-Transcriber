"""Precise review audio is cached separately and served with byte-exact ranges."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen
import wave

from FunASRNano.review_audio import prepare_review_audio

spec = importlib.util.spec_from_file_location("audio_review_launcher", Path(__file__).resolve().parents[1] / "cudavox-transcriber.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class ReviewAudioTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / "variable-rate.mp3"
        self.source.write_bytes(b"source audio remains untouched")

    def decode(self, source, target, **kwargs):
        with wave.open(str(target), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16000)
            audio.writeframes(b"\x00\x00" * 32000 + b"\x01\x02" * 16000)

    def test_cache_is_reused_and_invalidated_when_source_changes(self):
        original = self.source.read_bytes()
        with patch("FunASRNano.review_audio.convert_to_wav", side_effect=self.decode) as decode:
            first = prepare_review_audio(self.source, self.root / "cache")
            self.assertEqual(first, prepare_review_audio(self.source, self.root / "cache"))
            self.assertEqual(decode.call_count, 1)
            with wave.open(str(first), "rb") as audio:
                audio.setpos(2 * 16000)
                self.assertEqual(audio.readframes(1), b"\x01\x02")
            self.assertEqual(original, self.source.read_bytes())
            self.source.write_bytes(b"changed input")
            self.assertNotEqual(first, prepare_review_audio(self.source, self.root / "cache"))
            self.assertEqual(decode.call_count, 2)

    def test_review_endpoint_serves_pcm_bytes_at_exact_offsets(self):
        with patch("FunASRNano.review_audio.convert_to_wav", side_effect=self.decode):
            pcm = prepare_review_audio(self.source, self.root / "cache")
        data = pcm.read_bytes()
        offset = data.index(b"data") + 8 + 2 * 16000 * 2
        item = {"id": "recording", "audio": str(self.source)}
        with patch.object(launcher.Handler, "_find_item", return_value=item), patch.object(launcher, "load_settings"), patch("FunASRNano.review_audio.prepare_review_audio", return_value=pcm):
            server = launcher.ThreadingHTTPServer(("127.0.0.1", 0), launcher.Handler)
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                request = Request(f"http://127.0.0.1:{server.server_port}/api/audio?id=recording&timeline=recognition", headers={"Range": f"bytes={offset}-{offset+3}"})
                with urlopen(request, timeout=3) as response:
                    self.assertEqual(response.status, 206)
                    self.assertIn("wav", response.headers["Content-Type"])
                    self.assertEqual(response.headers["Content-Range"], f"bytes {offset}-{offset+3}/{len(data)}")
                    self.assertEqual(response.read(), b"\x01\x02" * 2)
            finally:
                server.shutdown()
                server.server_close()
                worker.join()


if __name__ == "__main__":
    unittest.main()
