"""Progress regressions without loading speech models or using the GPU."""

import importlib.util
import json
import logging
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
from urllib.request import urlopen

from FunASRNano.pipeline import CudaVoxPipeline
from FunASRNano.schemas import Settings, TranscriptSegment, VoiceprintIdentity

spec = importlib.util.spec_from_file_location(
    "cudavox_launcher", Path(__file__).resolve().parents[1] / "cudavox-transcriber.py"
)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class ProgressTests(unittest.TestCase):
    def setUp(self):
        launcher.STOP_REQUESTED.clear()
        launcher.UI_EVENTS.clear()
        launcher.UI_EVENT_OFFSET = 0
        launcher.JOB.clear()
        launcher.JOB.update(running=True, error="", done=0, total=1)

    def read_progress(self, after=0):
        server = launcher.ThreadingHTTPServer(("127.0.0.1", 0), launcher.Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with urlopen(f"http://127.0.0.1:{server.server_port}/api/logs?after={after}") as response:
                return json.load(response)
        finally:
            server.shutdown()
            server.server_close()
            worker.join()

    def test_reconnect_after_event_buffer_rollover(self):
        launcher.Handler._record_progress("asr_start", "start", {"total": 4000})
        for completed in range(1, 3501):
            launcher.Handler._record_progress("asr_progress", "progress", {
                "completed": completed, "total": 4000, "percent": completed / 40,
            })
        payload = self.read_progress(after=3500)
        self.assertEqual(payload["count"], 3501)
        self.assertEqual(len(payload["events"]), 1)
        self.assertEqual(payload["job"]["asr"]["completed"], 3500)
        # A refreshed page can recover its current progress even after start was trimmed.
        refreshed = self.read_progress()
        self.assertEqual(refreshed["job"]["asr"]["total"], 4000)
        self.assertEqual(refreshed["job"]["asr"]["completed"], 3500)
        self.assertIn("started_at", refreshed["job"]["asr"])

    def run_pipeline(self, failure=False):
        pipeline = object.__new__(CudaVoxPipeline)
        pipeline.settings = Settings()
        pipeline.device = "cpu"
        pipeline.logger = logging.getLogger("progress-test")
        pipeline.progress_callback = launcher.Handler._record_progress
        pipeline._gpu_memory = Mock(return_value={})
        pipeline._probe_duration = Mock(return_value=10)
        pipeline.diarizer = Mock()
        pipeline.diarizer.diarize.return_value = [
            TranscriptSegment(start=i, end=i+1, speaker_label="speaker_1")
            for i in range(2)
        ]
        identity = VoiceprintIdentity("speaker_1", "speaker_1", None, False)
        pipeline._resolve_voiceprints = Mock(return_value=({"speaker_1": identity}, {}, {}))
        pipeline.text_processor = Mock()
        pipeline.text_processor.summarize.return_value = ""
        pipeline.text_processor.structured_output.return_value = None
        backend = pipeline.asr_backend = Mock(name="backend")
        backend.name = "funasr"
        backend.model_name = "test-model"

        def prepare():
            state = self.read_progress()["job"]["asr"]
            self.assertEqual(state["phase"], "asr_loading")
            self.assertEqual(state["completed"], 0)

        def transcribe(_):
            state = self.read_progress()["job"]["asr"]
            self.assertEqual(state["phase"], "asr_segment")
            self.assertEqual(state["completed"], state["current"] - 1)
            self.assertIn("current_started_at", state)
            if failure:
                raise RuntimeError("model inference failed")
            return "test transcript"

        backend.prepare.side_effect = prepare
        backend.transcribe.side_effect = transcribe
        with tempfile.TemporaryDirectory() as tmp:
            pipeline.settings.app.output_dir = str(Path(tmp) / "out")
            pipeline.settings.app.temp_dir = str(Path(tmp) / "tmp")
            with patch("FunASRNano.pipeline.convert_to_wav"), patch("FunASRNano.pipeline.extract_wav_segment"), patch("FunASRNano.pipeline.write_transcript_outputs", return_value={}):
                pipeline.process_file(Path(tmp) / "input.wav")

    def test_model_loading_and_inflight_segment_are_visible(self):
        self.run_pipeline()
        state = launcher.JOB["asr"]
        self.assertEqual(state["phase"], "asr_done")
        self.assertEqual(state["completed"], 2)
        self.assertEqual(state["percent"], 100)
        self.assertEqual(state["remaining_seconds"], 0)

    def test_failed_segment_is_not_counted_as_completed(self):
        with self.assertRaisesRegex(RuntimeError, "model inference failed"):
            self.run_pipeline(failure=True)
        self.assertEqual(launcher.JOB["asr"]["completed"], 0)
        self.assertEqual(launcher.JOB["asr"]["current"], 1)


if __name__ == "__main__":
    unittest.main()
