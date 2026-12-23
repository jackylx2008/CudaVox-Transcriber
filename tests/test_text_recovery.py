"""Saved-text recovery must not alter recognition or reviewed speaker data."""

from copy import deepcopy
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from FunASRNano.schemas import Settings
from FunASRNano.text_recovery import FIELDS, recover_structured_output


class TextRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "recording.json"
        self.document = {
            "segments": [{"start": 0, "end": 10, "text": "abcdefghijklmno", "speaker_name": "A"}],
            "raw_segments": [{"raw_text": "recognized text"}],
            "speaker_review": {"speaker_1": {"status": "adopt", "speaker_id": "existing"}},
            "metadata": {"summary": "previous summary", "voiceprint_profiles": {"speaker_1": {}}},
        }
        self.path.write_text(json.dumps(self.document), encoding="utf-8")
        self.original = self.path.read_bytes()
        self.settings = Settings()
        self.settings.qwen_text.summary_input_max_chars = 10
        self.logger = logging.getLogger("text-recovery-test")

    def output(self, label):
        return {key: [label] for key in FIELDS}

    @patch("FunASRNano.text_recovery.LlamaCppServerManager")
    @patch("FunASRNano.text_recovery.QwenTextProcessor")
    def test_processes_all_text_and_only_updates_metadata(self, processor, manager):
        seen = []

        def generate(segments):
            seen.append(segments[0].text)
            return self.output(str(len(seen)))

        processor.return_value.structured_output.side_effect = generate
        result = recover_structured_output(self.path, self.settings, self.logger)
        self.assertEqual("".join(seen), "A: abcdefghijklmno")
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        for key in ("segments", "raw_segments", "speaker_review"):
            self.assertEqual(saved[key], self.document[key])
        self.assertEqual(saved["metadata"]["summary"], "previous summary")
        self.assertEqual(saved["metadata"]["structured"]["topics"], ["1", "2"])
        self.assertEqual(Path(result["backup"]).read_bytes(), self.original)
        processor.reset_mock()
        self.assertEqual(recover_structured_output(self.path, self.settings, self.logger)["status"], "already_complete")
        processor.assert_not_called()

    @patch("FunASRNano.text_recovery.LlamaCppServerManager")
    @patch("FunASRNano.text_recovery.QwenTextProcessor")
    def test_failure_preserves_source_and_resume_reuses_completed_chunks(self, processor, manager):
        processor.return_value.structured_output.side_effect = [self.output("first"), None]
        with self.assertRaisesRegex(RuntimeError, "JSON"):
            recover_structured_output(self.path, self.settings, self.logger)
        self.assertEqual(self.path.read_bytes(), self.original)
        processor.return_value.structured_output.reset_mock()
        processor.return_value.structured_output.side_effect = [self.output("second")]
        recover_structured_output(self.path, self.settings, self.logger)
        self.assertEqual(processor.return_value.structured_output.call_count, 1)

    @patch("FunASRNano.text_recovery.LlamaCppServerManager")
    @patch("FunASRNano.text_recovery.QwenTextProcessor")
    def test_concurrent_review_is_not_overwritten(self, processor, manager):
        changed = deepcopy(self.document)
        changed["speaker_review"]["speaker_1"]["speaker_id"] = "reviewed"

        def generate(_):
            self.path.write_text(json.dumps(changed), encoding="utf-8")
            return self.output("done")

        processor.return_value.structured_output.side_effect = generate
        with self.assertRaisesRegex(RuntimeError, "人工审核"):
            recover_structured_output(self.path, self.settings, self.logger)
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8")), changed)


if __name__ == "__main__":
    unittest.main()
