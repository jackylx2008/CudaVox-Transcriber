"""A new per-clip identity must not relabel the entire detected speaker."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

spec = importlib.util.spec_from_file_location("review_launcher", Path(__file__).resolve().parents[1] / "cudavox-transcriber.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class SegmentReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.path = root / "recording.json"
        self.db = root / "voiceprints"
        self.db.mkdir()
        self.original = {
            "raw_segments": [dict(start=0, end=2, text="first", speaker_label="SPEAKER_02", speaker_id="SPEAKER_02"),
                             dict(start=3, end=5, text="second", speaker_label="SPEAKER_02", speaker_id="SPEAKER_02")],
            "segments": [dict(start=0, end=5, text="firstsecond", speaker_label="SPEAKER_02", speaker_id="SPEAKER_02")],
            "metadata": {"structured": {"topics": ["preserved"]}},
        }
        self.path.write_text(json.dumps(self.original), encoding="utf-8")
        self.item = {"id": "recording", "audio": str(root / "source.wav"), "json": str(self.path), "voiceprints": str(self.db)}
        self.assignments = {"0": "SPEAKER_02", "1": "manual_alice"}
        self.decisions = {"SPEAKER_02": {"status": "pending"}, "manual_alice": {"sample_indices": [1]}}

    def register(self, item, payload, label, name, indices, denoise):
        self.assertEqual((label, name, indices), ("manual_alice", "Alice", [1]))
        (self.db / "speakers.json").write_text(json.dumps({"speakers": {"speaker_0099": {"speaker_name": name}}}), encoding="utf-8")
        return "speaker_0099"

    def test_registration_only_uses_assigned_clip_and_survives_reload(self):
        with patch.object(launcher.Handler, "_register_voiceprint", side_effect=self.register) as register:
            launcher.Handler._save_marks(self.item, self.decisions, self.assignments, {"manual_alice": "Alice"})
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            self.assertEqual(saved["raw_segments"][0]["speaker_id"], "SPEAKER_02")
            self.assertEqual(saved["raw_segments"][1]["speaker_id"], "speaker_0099")
            self.assertEqual(saved["raw_segments"][1]["speaker_label"], "SPEAKER_02")
            self.assertEqual([s["text"] for s in saved["segments"]], ["first", "second"])
            self.assertEqual(saved["segments"][1]["speaker_name"], "Alice")
            self.assertEqual(saved["metadata"]["structured"], self.original["metadata"]["structured"])
            self.assertIn("Alice", self.path.with_suffix(".srt").read_text(encoding="utf-8"))
            with patch.object(launcher, "_load_recording_index", return_value={"recording": self.item}):
                review = launcher.Handler._review_items()[0]
                self.assertEqual(review["manual_speakers"], {"manual_alice": "Alice"})
                self.assertEqual(review["speakers"][0]["samples"][1]["assignment"], "manual_alice")
                self.assertEqual([entry["raw_indices"] for entry in review["transcript"]], [[0], [1]])
                self.assertEqual([entry["text"] for entry in review["transcript"]], ["first", "second"])
            # A second save reuses the existing registration rather than adding another.
            launcher.Handler._save_marks(self.item, self.decisions, self.assignments, {"manual_alice": "Alice"})
            self.assertEqual(register.call_count, 1)

    def test_empty_name_or_wrong_samples_never_register(self):
        original = self.path.read_bytes()
        with patch.object(launcher.Handler, "_register_voiceprint") as register:
            with self.assertRaises(ValueError):
                launcher.Handler._save_marks(self.item, self.decisions, self.assignments, {"manual_alice": " "})
            bad = {"manual_alice": {"sample_indices": [0]}}
            with self.assertRaises(ValueError):
                launcher.Handler._save_marks(self.item, bad, self.assignments, {"manual_alice": "Alice"})
            register.assert_not_called()
            self.assertEqual(original, self.path.read_bytes())

    def test_whole_document_paragraph_keeps_text_and_timing_when_reassigned(self):
        with patch.object(launcher.Handler, "_register_voiceprint", side_effect=self.register):
            decisions = {"manual_alice": {"sample_indices": [1]}}
            launcher.Handler._save_marks(self.item, decisions, {"0": "manual_alice", "1": "manual_alice"}, {"manual_alice": "Alice"})
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(len(saved["segments"]), 1)
        self.assertEqual(saved["segments"][0]["text"], "firstsecond")
        self.assertEqual((saved["segments"][0]["start"], saved["segments"][0]["end"]), (0, 5))
        self.assertEqual(saved["segments"][0]["speaker_name"], "Alice")

    def test_edited_overlap_text_and_unknown_speaker_are_preserved_in_all_outputs(self):
        for mode, expected in (("overlap", "多人重叠"), ("skip", "说话人待定")):
            with self.subTest(mode=mode):
                self.path.write_text(json.dumps(self.original), encoding="utf-8")
                edits = {"0": {"text": "已核对内容 [听不清]", "speech_mode": mode}}
                with patch.object(launcher.Handler, "_register_voiceprint") as register:
                    launcher.Handler._save_marks(self.item, {}, {"0": "SPEAKER_02", "1": "SPEAKER_02"}, {}, edits)
                    register.assert_not_called()
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                self.assertEqual(len(saved["segments"]), 1)
                segment = saved["segments"][0]
                self.assertEqual(segment["text"], "已核对内容 [听不清]")
                self.assertEqual(segment["original_text"], "firstsecond")
                self.assertEqual(segment["speaker_name"], expected)
                self.assertEqual(segment["speaker_id"], "")
                self.assertEqual((segment["start"], segment["end"]), (0, 5))
                self.assertEqual([raw["text"] for raw in saved["raw_segments"]], ["first", "second"])
                self.assertTrue(saved["metadata"]["text_postprocessing_needs_refresh"])
                for suffix in (".txt", ".srt"):
                    text = self.path.with_suffix(suffix).read_text(encoding="utf-8")
                    self.assertIn("已核对内容 [听不清]", text)
                    self.assertIn(expected, text)
                # A normal subsequent save must retain the corrected text and mode.
                launcher.Handler._save_marks(self.item, {}, saved["segment_assignments"], {})
                again = json.loads(self.path.read_text(encoding="utf-8"))
                self.assertEqual(again["segments"][0]["text"], segment["text"])
                self.assertEqual(again["segments"][0]["speech_mode"], mode)

    def test_overlap_cannot_be_registered_even_if_request_selects_its_audio(self):
        edits = {"0": {"text": "reviewed", "speech_mode": "overlap"}}
        before = self.path.read_bytes()
        with patch.object(launcher.Handler, "_register_voiceprint") as register:
            with self.assertRaises(ValueError):
                launcher.Handler._save_marks(self.item, self.decisions, self.assignments, {"manual_alice": "Alice"}, edits)
            register.assert_not_called()
        self.assertEqual(self.path.read_bytes(), before)

    def test_confirmed_existing_identity_uses_its_name_in_document_and_options(self):
        (self.db / "speakers.json").write_text(json.dumps({"speakers": {"speaker_0099": {"speaker_name": "Alice"}}}), encoding="utf-8")
        launcher.Handler._save_marks(self.item, {"SPEAKER_02": {"status": "adopt", "speaker_id": "speaker_0099"}}, {"0": "SPEAKER_02", "1": "SPEAKER_02"}, {})
        with patch.object(launcher, "_load_recording_index", return_value={"recording": self.item}):
            review = launcher.Handler._review_items()[0]
        self.assertEqual(review["speakers"][0]["display_name"], "Alice")
        self.assertEqual(review["transcript"][0]["speaker_name"], "Alice")
        for suffix in (".txt", ".srt"):
            self.assertIn("Alice", self.path.with_suffix(suffix).read_text(encoding="utf-8"))

    def test_failed_output_replacement_restores_all_existing_files(self):
        from FunASRNano.review_io import publish_review
        outputs = {self.path: "new JSON", self.path.with_suffix(".txt"): "new TXT", self.path.with_suffix(".srt"): "new SRT"}
        for path in outputs:
            path.write_text("original " + path.suffix, encoding="utf-8")
        originals = {path: path.read_bytes() for path in outputs}
        real_replace = Path.replace
        count = 0

        def fail_second(source, target):
            nonlocal count
            count += 1
            if Path(target).suffix == ".txt":
                raise PermissionError("test output is locked")
            return real_replace(source, target)

        with patch.object(Path, "replace", fail_second), patch("FunASRNano.review_io.sleep"):
            with self.assertRaises(PermissionError):
                publish_review(outputs)
        self.assertEqual({path: path.read_bytes() for path in outputs}, originals)

    def test_transient_lock_retries_and_unchanged_library_is_not_replaced(self):
        from FunASRNano.review_io import write_text_if_changed
        path = self.db / "speakers.json"
        path.write_text("old", encoding="utf-8")
        real_replace = Path.replace
        attempts = []

        def locked_once(source, target):
            attempts.append(source)
            if len(attempts) == 1:
                raise PermissionError("brief sharing lock")
            return real_replace(source, target)

        with patch.object(Path, "replace", locked_once), patch("FunASRNano.review_io.sleep") as sleep:
            self.assertTrue(write_text_if_changed(path, "new"))
            self.assertEqual(len(attempts), 2)
            sleep.assert_called_once_with(0.03)
        with patch.object(Path, "replace") as replace:
            self.assertFalse(write_text_if_changed(path, "new"))
            replace.assert_not_called()
        self.assertEqual(list(self.db.glob("*.tmp")), [])

    def test_registration_retry_reuses_profile_already_written_to_library(self):
        info = {"speaker_name": "Alice", "mark": "Alice", "local_speaker_first_seen": "manual_alice",
                "source_files": [str(Path(self.item["audio"]).resolve())]}
        path = self.db / "speakers.json"
        path.write_text(json.dumps({"speakers": {"speaker_0099": info}}, ensure_ascii=False, indent=2), encoding="utf-8")
        before = path.stat().st_mtime_ns
        found = launcher.Handler._register_voiceprint(self.item, {}, "manual_alice", "Alice", [1])
        self.assertEqual(found, "speaker_0099")
        self.assertEqual(path.stat().st_mtime_ns, before)

    def test_failed_save_request_is_restored_as_a_draft_until_retry_succeeds(self):
        body = {"id": "recording", "decisions": self.decisions, "segment_assignments": self.assignments,
                "manual_speakers": {"manual_alice": "Alice"}}
        with patch.object(launcher, "ROOT", self.path.parent), patch.object(launcher.Handler, "_find_item", return_value=self.item), patch.object(launcher, "_load_recording_index", return_value={"recording": self.item}), patch.object(launcher.logging, "getLogger"):
            server = launcher.ThreadingHTTPServer(("127.0.0.1", 0), launcher.Handler)
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            request = Request(f"http://127.0.0.1:{server.server_port}/api/review/save", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
            try:
                with patch.object(launcher.Handler, "_save_marks", side_effect=PermissionError("locked")):
                    with self.assertRaises(HTTPError) as error:
                        urlopen(request, timeout=3)
                    self.assertEqual(error.exception.code, 400)
                self.assertEqual(launcher.Handler._review_items()[0]["draft"], body)
                with patch.object(launcher.Handler, "_save_marks"):
                    with urlopen(request, timeout=3) as response:
                        self.assertEqual(response.status, 200)
                        self.assertEqual(response.headers["Cache-Control"], "no-store")
                self.assertFalse(launcher.Handler._review_draft_path("recording").exists())
            finally:
                server.shutdown()
                server.server_close()
                worker.join()


if __name__ == "__main__":
    unittest.main()
