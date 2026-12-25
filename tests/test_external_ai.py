import json
import unittest
from unittest.mock import MagicMock, Mock, patch
from urllib.error import HTTPError

from FunASRNano.llamacpp_runtime import LlamaCppServerManager
from FunASRNano.qwen_text_service import FIELDS, QwenTextProcessor
from FunASRNano.schemas import Settings, TranscriptSegment


class ExternalAITest(unittest.TestCase):
    def setUp(self):
        settings = Settings()
        self.manager = LlamaCppServerManager(settings.llamacpp, Mock())
        self.processor = QwenTextProcessor(settings.qwen_text, Mock(), self.manager)
        self.processor.progress_callback = Mock()
        self.segments = [TranscriptSegment(0, 1, text="测试")]

    @patch("FunASRNano.llamacpp_runtime.time.sleep")
    @patch("urllib.request.urlopen")
    def test_health_recovers(self, request, sleep):
        request.side_effect = [TimeoutError(), MagicMock()]
        self.manager.ensure_server()
        self.assertEqual(request.call_count, 2)
        sleep.assert_called_once()

    @patch("urllib.request.urlopen")
    def test_auth_does_not_retry(self, request):
        request.side_effect = HTTPError("http://localhost/health", 401, "Unauthorized", {}, None)
        with self.assertRaisesRegex(RuntimeError, "401"):
            self.manager.ensure_server()
        request.assert_called_once()

    @patch("urllib.request.urlopen")
    def test_generation_timeout(self, request):
        request.side_effect = [MagicMock(), TimeoutError()]
        self.assertIsNone(self.processor.structured_output(self.segments))
        self.assertEqual(request.call_count, 2)
        self.assertIn("300 秒", self.processor.progress_callback.call_args.args[1])

    def test_fenced_json(self):
        data = dict.fromkeys(FIELDS, [])
        with patch.object(self.processor, "_chat", return_value="```json\n"+json.dumps(data)+"\n```"):
            self.assertEqual(self.processor.structured_output(self.segments), data)
