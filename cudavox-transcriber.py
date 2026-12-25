"""启动本机 HTML 转写工作台。

用途：选择本地音频文件或文件夹，执行转写，并将结果保存到用户选择的目录。
配置：模型、ASR 与声纹参数仍从项目配置读取；输入和输出路径由 HTML 页面当次选择，
不从 YAML 或 env 文件读取。外部 AI 服务必须由其管理程序预先启动。
示例：python cudavox-transcriber.py
输出：浏览器工作台地址显示在控制台；转写文件由页面写入用户选择的本地目录。
"""

from __future__ import annotations

import logging
import json
import hashlib
import mimetypes
import shutil
import subprocess
import threading
import time
import webbrowser
from datetime import datetime
from tkinter import Tk, filedialog
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from logging_config import get_logger, setup_logger
from FunASRNano.audio import resolve_audio_files
from FunASRNano.config import load_settings
from FunASRNano.pipeline import CudaVoxPipeline
from FunASRNano.audio import format_timestamp
from FunASRNano.review_io import write_text_if_changed

ROOT = Path(__file__).resolve().parent
UI = ROOT / "web" / "index.html"
LOGS: list[str] = []
UI_EVENTS: list[dict] = []
UI_EVENT_OFFSET = 0
LOG_LOCK = threading.Lock()
JOB = {"running": False, "error": "", "done": 0, "total": 0}
STOP_REQUESTED = threading.Event()
VOICEPRINT_DB_LOCK = threading.Lock()
CURRENT_ITEMS: list[dict[str, str]] = []
RECORDING_DB = ROOT / ".cudavox" / "recordings.json"


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_recording_index() -> dict[str, dict]:
    if not RECORDING_DB.is_file():
        return {}
    try:
        data = json.loads(RECORDING_DB.read_text(encoding="utf-8"))
        return data.get("recordings", {})
    except (OSError, json.JSONDecodeError):
        return {}


def _save_recording_index(recordings: dict[str, dict]) -> None:
    RECORDING_DB.parent.mkdir(parents=True, exist_ok=True)
    temp_path = RECORDING_DB.with_suffix(".json.tmp")
    temp_path.write_text(json.dumps({"version": 1, "recordings": recordings}, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(RECORDING_DB)


class UiLogHandler(logging.Handler):
    def __init__(self, logger):
        super().__init__()
        self.logger = logger

    def emit(self, record):
        message = record.getMessage()
        summary = self._summarize(message, record.levelno)
        if not summary:
            return
        line = f"{datetime.fromtimestamp(record.created):%Y-%m-%d %H:%M:%S}  {summary}"
        with LOG_LOCK:
            LOGS.append(line)
            if len(LOGS) > 2000:
                del LOGS[:500]

    @staticmethod
    def _summarize(message: str, level: int) -> str:
        if message.startswith("任务进度："):
            return message
        if message.startswith("开始处理：") or message.startswith("开始处理:"):
            source = message.split(":", 1)[-1].strip()
            return f"开始处理：{Path(source).name}"
        if "音频标准化完成" in message:
            return "音频格式整理完成"
        if "开始说话人分离" in message:
            return "正在识别说话人"
        if "说话人分离完成" in message:
            return "说话人识别完成" + (f"（{message.split(':')[-1].strip()}）" if ":" in message else "")
        if "开始声纹归一化匹配" in message:
            return "正在匹配说话人声纹"
        if message.startswith("文本合并完成"):
            return "转写文本整理完成"
        if message.startswith("处理完成:") or message.startswith("处理完成："):
            return f"音频处理完成：{Path(message.split(':', 1)[-1].strip()).name}"
        if "全部完成，结果目录" in message:
            return message
        if level >= logging.ERROR:
            return f"处理错误：{message.splitlines()[0][:240]}"
        if level >= logging.WARNING:
            if "pyannote 未返回标准分段结果" in message:
                return "说话人识别使用了整段音频兜底"
            if "可用时长不足" in message:
                return "部分说话人片段较短，已使用临时身份"
            if "跳过" in message or "失败" in message or "不可用" in message:
                return f"提示：{message.splitlines()[0][:180]}"
        return ""


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            payload = UI.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.path == "/review":
            payload = (ROOT / "web" / "review.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.path == "/api/voiceprints":
            self._json_response({"speakers": self._voiceprint_library()})
            return
        if self.path.startswith("/api/voiceprint-audio"):
            from urllib.parse import parse_qs, urlparse
            speaker_id = parse_qs(urlparse(self.path).query).get("id", [""])[0]
            audio_path = self._voiceprint_profile_path(speaker_id)
            if audio_path is None or not audio_path.is_file():
                self.send_error(404, "没有找到该说话人的特征音频")
                return
            self._serve_audio(audio_path)
            return
        if self.path.startswith("/api/review/items"):
            self._json_response({"items": self._review_items()})
            return
        if self.path.startswith("/api/review/voiceprints"):
            from urllib.parse import parse_qs, urlparse
            item = self._find_item(parse_qs(urlparse(self.path).query).get("id", [""])[0])
            if item is None:
                self._json_response({"voiceprints": []}, status=404)
            else:
                self._json_response({"voiceprints": self._voiceprints(item)})
            return
        if self.path.startswith("/api/audio"):
            from urllib.parse import parse_qs, urlparse
            item_id = parse_qs(urlparse(self.path).query).get("id", [""])[0]
            item = self._find_item(item_id)
            if item is None:
                self.send_error(404)
                return
            audio_path = Path(item["audio"])
            if parse_qs(urlparse(self.path).query).get("timeline", [""])[0] == "recognition":
                from FunASRNano.review_audio import prepare_review_audio
                try:
                    audio_path = prepare_review_audio(audio_path, ROOT / ".cudavox" / "review-audio", load_settings().app.ffmpeg_bin)
                except Exception as exc:
                    logging.getLogger(__name__).exception("审核音频时间轴准备失败")
                    self._json_response({"error": f"无法准备精确定位音频：{exc}"}, status=500)
                    return
                self._serve_audio(audio_path)
                return
            if not audio_path.is_file():
                self.send_error(404, "音频文件不存在")
                return
            size = audio_path.stat().st_size
            byte_range = self.headers.get("Range", "")
            start, end = 0, size - 1
            status = 200
            if byte_range.startswith("bytes="):
                try:
                    left, right = byte_range[6:].split("-", 1)
                    start = int(left or 0)
                    end = int(right) if right else size - 1
                    end = min(end, size - 1)
                    status = 206
                except ValueError:
                    self.send_error(416)
                    return
                if start > end or start >= size:
                    self.send_error(416)
                    return
            self.send_response(status)
            self.send_header("Content-Type", mimetypes.guess_type(audio_path.name)[0] or "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with audio_path.open("rb") as source:
                source.seek(start)
                remaining = end - start + 1
                while remaining and (chunk := source.read(min(1024 * 256, remaining))):
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            return
        if self.path.startswith("/api/preview"):
            from urllib.parse import parse_qs, urlparse
            audio_path = Path(parse_qs(urlparse(self.path).query).get("path", [""])[0]).expanduser()
            if not audio_path.is_file():
                self.send_error(404, "音频文件不存在")
                return
            size = audio_path.stat().st_size
            byte_range = self.headers.get("Range", "")
            start, end, status = 0, size - 1, 200
            if byte_range.startswith("bytes="):
                try:
                    left, right = byte_range[6:].split("-", 1)
                    start, end = int(left or 0), min(int(right) if right else size - 1, size - 1)
                    status = 206
                except ValueError:
                    self.send_error(416)
                    return
                if start > end or start >= size:
                    self.send_error(416)
                    return
            self.send_response(status)
            self.send_header("Content-Type", mimetypes.guess_type(audio_path.name)[0] or "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with audio_path.open("rb") as source:
                source.seek(start)
                remaining = end - start + 1
                while remaining and (chunk := source.read(min(1024 * 256, remaining))):
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            return
        if self.path.startswith("/api/logs"):
            try:
                after = int(self.path.split("after=", 1)[1]) if "after=" in self.path else 0
            except ValueError:
                after = 0
            with LOG_LOCK:
                count = UI_EVENT_OFFSET + len(UI_EVENTS)
                start = max(0, after - UI_EVENT_OFFSET) if after <= count else 0
                payload = json.dumps({"events": UI_EVENTS[start:], "count": count, "job": JOB}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_error(404)

    def do_POST(self):
        global UI_EVENT_OFFSET
        if self.path in ("/api/select-files", "/api/select-folder", "/api/select-output"):
            root = Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            root.update_idletasks()
            if self.path.endswith("select-files"):
                selection = filedialog.askopenfilenames(parent=root, title="选择音频文件", filetypes=[("音频文件", "*.wav *.mp3 *.m4a *.flac *.aac *.ogg"), ("所有文件", "*.*")])
                value = list(selection)
            else:
                selection = filedialog.askdirectory(parent=root, title="选择音频文件夹" if self.path.endswith("select-folder") else "选择输出文件夹")
                value = selection or ""
            root.destroy()
            self._json_response({"selection": value})
            return
        if self.path == "/api/review/save":
            data = None
            item = None
            try:
                size = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(size).decode("utf-8"))
                item = self._find_item(str(data.get("id", "")))
                if item is None:
                    raise ValueError("当前任务中没有找到这条音频记录。")
                self._save_marks(item, data.get("decisions", {}), data.get("segment_assignments", {}), data.get("manual_speakers", {}), data.get("paragraph_edits", {}))
                try:
                    self._review_draft_path(item["id"]).unlink(missing_ok=True)
                except OSError:
                    logging.getLogger(__name__).warning("审核已保存，但旧草稿清理失败")
                self._json_response({"saved": True})
            except Exception as exc:
                if item is not None and isinstance(data, dict):
                    try:
                        draft_path = self._review_draft_path(item["id"])
                        draft_path.parent.mkdir(parents=True, exist_ok=True)
                        write_text_if_changed(draft_path, json.dumps(data, ensure_ascii=False, indent=2))
                    except OSError:
                        logging.getLogger(__name__).exception("保存失败的审核草稿备份失败")
                logging.getLogger(__name__).exception("声纹审核保存失败")
                self._json_response({"error": str(exc)}, status=400)
            return
        if self.path == "/api/stop":
            if JOB["running"]:
                STOP_REQUESTED.set()
                JOB["stage"] = "正在停止转写…"
                self._json_response({"stopping": True})
            else:
                self._json_response({"stopping": False})
            return
        if self.path != "/api/transcribe":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            options = json.loads(self.rfile.read(length).decode("utf-8"))
            inputs = [Path(path) for path in options.get("inputs", [])]
            output_dir = Path(options.get("output", "")).expanduser()
            if not inputs or not output_dir.is_dir():
                raise ValueError("请先选择有效的音频输入和输出文件夹。")
            if JOB["running"]:
                raise RuntimeError("已有转写任务正在运行。")
            with LOG_LOCK:
                LOGS.clear()
                UI_EVENTS.clear()
                UI_EVENT_OFFSET = 0
            STOP_REQUESTED.clear()
            JOB.update(running=True, error="", ai_warning="", done=0, total=0, stage="等待处理", completed=0, segments=0, percent=0, gpu={}, asr={})
            threading.Thread(target=self._run_job, args=(inputs, output_dir), daemon=True).start()
            self._json_response({"started": True})
        except Exception as exc:
            self._json_response({"error": str(exc)}, status=400)

    def _run_job(self, inputs: list[Path], output_dir: Path) -> None:
        try:
            settings = load_settings()
            settings.app.input_files = [str(path) for path in inputs]
            settings.app.input_path = ""
            settings.app.output_dir = str(output_dir)
            settings.app.temp_dir = str(output_dir / ".cudavox_tmp")
            voiceprint_db = Path(settings.campp.db_dir).expanduser()
            if not voiceprint_db.is_absolute():
                voiceprint_db = ROOT / voiceprint_db
            settings.campp.db_dir = str(voiceprint_db.resolve())
            pipeline = CudaVoxPipeline(settings)
            pipeline.logger.addHandler(UiLogHandler(pipeline.logger))
            pipeline.progress_callback = self._record_progress
            pipeline.text_processor.progress_callback = pipeline._notify_progress
            files = resolve_audio_files(settings.app.input_files, "", settings.app.supported_extensions)
            JOB["total"] = len(files)
            with LOG_LOCK:
                CURRENT_ITEMS.clear()
            for path in files:
                if STOP_REQUESTED.is_set():
                    break
                pipeline.logger.info("任务进度：%s/%s，处理 %s", JOB['done'] + 1, len(files), path)
                result = pipeline.process_file(path)
                if STOP_REQUESTED.is_set():
                    break
                json_file = result.get("json")
                if json_file:
                    file_hash = _file_hash(path)
                    item = {"id": file_hash, "hash": file_hash, "audio": str(path.resolve()), "json": json_file,
                            "voiceprints": settings.campp.db_dir, "updated_at": datetime.now().isoformat(timespec="seconds")}
                    with LOG_LOCK:
                        CURRENT_ITEMS.append(item)
                    recordings = _load_recording_index()
                    recordings[file_hash] = item
                    _save_recording_index(recordings)
                JOB["done"] += 1
            pipeline.logger.info("全部完成，结果目录：%s", output_dir.resolve())
        except Exception as exc:
            if STOP_REQUESTED.is_set():
                JOB["error"] = ""
                JOB["stage"] = "转写已停止"
            else:
                JOB["error"] = str(exc)
                logging.getLogger(__name__).exception("HTML 转写任务失败")
        finally:
            with LOG_LOCK:
                if JOB.get("asr"):
                    JOB["asr"]["finished_at"] = time.time()
                JOB["running"] = False

    def _json_response(self, value, status=200):
        payload = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    @staticmethod
    def _record_progress(stage: str, message: str, details: dict) -> None:
        global UI_EVENT_OFFSET
        if STOP_REQUESTED.is_set():
            raise RuntimeError("用户已停止转写")
        now = datetime.now()
        timestamp = time.time()
        event = {"time": now.strftime("%Y-%m-%d %H:%M:%S"), "timestamp": timestamp, "stage": stage, "message": message, **details}
        with LOG_LOCK:
            UI_EVENTS.append(event)
            if len(UI_EVENTS) > 3000:
                del UI_EVENTS[:500]
                UI_EVENT_OFFSET += 500
            JOB["stage"] = message
            if stage == "external_ai_error":
                JOB["ai_warning"] = message
            if stage == "audio":
                JOB["asr"] = {}
            if stage.startswith("asr_"):
                if stage == "asr_start":
                    JOB["asr"] = {"started_at": timestamp, "completed": 0, "percent": 0}
                state = JOB.setdefault("asr", {})
                state.update(details, phase=stage, message=message, updated_at=timestamp)
                if stage in ("asr_loading", "asr_segment"):
                    state["current_started_at"] = timestamp
            if stage == "asr_start":
                JOB.update(completed=0, segments=details.get("total", 0), percent=0, gpu=details.get("gpu", {}))
            elif stage == "asr_progress":
                JOB.update(completed=details.get("completed", 0), segments=details.get("total", 0), percent=details.get("percent", 0), gpu=details.get("gpu", {}))

    @staticmethod
    def _find_item(item_id: str):
        with LOG_LOCK:
            current = next((dict(item) for item in CURRENT_ITEMS if item["id"] == item_id), None)
        return current or dict(_load_recording_index().get(item_id, {})) or None

    @staticmethod
    def _review_draft_path(item_id: str) -> Path:
        key = hashlib.sha256(str(item_id).encode("utf-8")).hexdigest()
        return ROOT / ".cudavox" / "review-drafts" / f"{key}.json"

    @classmethod
    def _review_items(cls):
        items_by_id = _load_recording_index()
        with LOG_LOCK:
            items_by_id.update({item["id"]: dict(item) for item in CURRENT_ITEMS})
        items = list(items_by_id.values())
        result = []
        for item in items:
            path = Path(item["json"])
            if not path.is_file():
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            speakers = {}
            recommendations = payload.get("metadata", {}).get("voiceprint_recommendations", {})
            for segment_index, segment in enumerate(payload.get("raw_segments", [])):
                label = segment.get("speaker_label") or segment.get("local_speaker") or ""
                if not label:
                    continue
                info = speakers.setdefault(label, {"speaker": label, "samples": [], "recommendations": recommendations.get(label, [])})
                info["samples"].append({"index": segment_index, "start": segment.get("start", 0), "end": segment.get("end", 0), "text": segment.get("text", ""), "assignment": payload.get("segment_assignments", {}).get(str(segment_index), label)})
            known_names = {v["speaker_id"]: v["speaker_name"] for v in cls._voiceprints(item)}
            for label, info in speakers.items():
                decision = payload.get("speaker_review", {}).get(label, {})
                info["display_name"] = decision.get("mark") or known_names.get(decision.get("speaker_id")) or label
            transcript = []
            for index, segment in enumerate(payload.get("segments", [])):
                label = segment.get("speaker_label") or segment.get("local_speaker", "")
                indices = [i for i, raw in enumerate(payload.get("raw_segments", []))
                           if (raw.get("speaker_label") or raw.get("local_speaker", "")) == label
                           and float(raw.get("start", 0)) >= float(segment.get("start", 0)) - 0.001
                           and float(raw.get("end", 0)) <= float(segment.get("end", 0)) + 0.001]
                transcript.append({"index": index, "start": segment.get("start", 0), "end": segment.get("end", 0),
                                   "text": segment.get("text", ""), "original_text": segment.get("original_text", segment.get("raw_text", segment.get("text", ""))),
                                   "speech_mode": segment.get("speech_mode", "single"), "speaker": label,
                                   "speaker_name": segment.get("speaker_name") or segment.get("speaker_id") or label,
                                   "assignment": segment.get("reviewed_speaker_label") or payload.get("segment_assignments", {}).get(str(indices[0]) if indices else "", label),
                                   "raw_indices": indices})
            draft = None
            draft_path = cls._review_draft_path(item["id"])
            if draft_path.is_file():
                try:
                    draft = json.loads(draft_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    pass
            result.append({"draft": draft, "id": item["id"], "name": Path(item["audio"]).name, "audio": item["audio"], "speakers": list(speakers.values()), "transcript": transcript, "decisions": payload.get("speaker_review", {}), "manual_speakers": payload.get("manual_speakers", {})})
        return result

    @staticmethod
    def _voiceprints(item: dict) -> list[dict[str, str]]:
        metadata = Path(item.get("voiceprints", "")) / "speakers.json"
        if not metadata.is_file():
            return []
        try:
            data = json.loads(metadata.read_text(encoding="utf-8"))
            return [{"speaker_id": str(sid), "speaker_name": str(info.get("speaker_name") or sid)}
                    for sid, info in data.get("speakers", {}).items()]
        except (OSError, json.JSONDecodeError):
            return []

    @staticmethod
    def _voiceprint_db_dir() -> Path:
        return Path(load_settings().campp.db_dir).expanduser().resolve()

    @classmethod
    def _voiceprint_library(cls) -> list[dict]:
        metadata_path = cls._voiceprint_db_dir() / "speakers.json"
        if not metadata_path.is_file():
            return []
        try:
            speakers = json.loads(metadata_path.read_text(encoding="utf-8")).get("speakers", {})
        except (OSError, json.JSONDecodeError):
            return []
        result = []
        for speaker_id, info in speakers.items():
            profile_path = Path(info.get("profile_audio", ""))
            result.append({
                "speaker_id": str(speaker_id),
                "speaker_name": str(info.get("speaker_name") or speaker_id),
                "mark": str(info.get("mark") or ""),
                "num_samples": int(info.get("num_samples", 1)),
                "profile_available": profile_path.is_file(),
            })
        return result

    @classmethod
    def _voiceprint_profile_path(cls, speaker_id: str) -> Path | None:
        if not speaker_id or Path(speaker_id).name != speaker_id:
            return None
        metadata_path = cls._voiceprint_db_dir() / "speakers.json"
        try:
            info = json.loads(metadata_path.read_text(encoding="utf-8")).get("speakers", {}).get(speaker_id)
        except (OSError, json.JSONDecodeError):
            return None
        if not info or not info.get("profile_audio"):
            return None
        db_dir = cls._voiceprint_db_dir()
        profile_path = Path(info["profile_audio"]).resolve()
        if not profile_path.is_relative_to(db_dir):
            return None
        return profile_path

    def _serve_audio(self, audio_path: Path) -> None:
        size = audio_path.stat().st_size
        byte_range = self.headers.get("Range", "")
        start, end, status = 0, size - 1, 200
        if byte_range.startswith("bytes="):
            try:
                left, right = byte_range[6:].split("-", 1)
                start = int(left or 0)
                end = min(int(right) if right else size - 1, size - 1)
                status = 206
            except ValueError:
                self.send_error(416)
                return
            if start > end or start >= size:
                self.send_error(416)
                return
        self.send_response(status)
        self.send_header("Content-Type", mimetypes.guess_type(audio_path.name)[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with audio_path.open("rb") as source:
            source.seek(start)
            remaining = end - start + 1
            while remaining and (chunk := source.read(min(1024 * 256, remaining))):
                self.wfile.write(chunk)
                remaining -= len(chunk)

    @staticmethod
    def _register_voiceprint(item: dict[str, str], payload: dict, local_speaker: str, name: str, selected_indices: list[int], denoise: bool = False) -> str:
        # A previous save may have registered the profile before an output write failed.
        # Reuse that identity on retry instead of creating a duplicate.
        metadata_path = Path(item["voiceprints"]) / "speakers.json"
        with VOICEPRINT_DB_LOCK:
            if metadata_path.is_file():
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                source = str(Path(item["audio"]).resolve())
                for speaker_id, info in metadata.get("speakers", {}).items():
                    if info.get("local_speaker_first_seen") == local_speaker and source in info.get("source_files", []):
                        info.update(speaker_name=name, mark=name)
                        write_text_if_changed(metadata_path, json.dumps(metadata, ensure_ascii=False, indent=2))
                        return speaker_id
        profile = None
        if not isinstance(profile, dict) or not profile.get("embedding") or not profile.get("audio_path"):
            from FunASRNano.audio import build_profile_wav, convert_to_wav
            from FunASRNano.config import load_settings
            from FunASRNano.runtime import resolve_device
            from FunASRNano.voiceprint_service import VoiceprintStore

            spans = [
                (float(segment.get("start", 0)), float(segment.get("end", 0)))
                for index, segment in enumerate(payload.get("raw_segments", []))
                if index in selected_indices and payload.get("segment_assignments", {}).get(str(index), segment.get("speaker_label") or segment.get("local_speaker", "")) == local_speaker
            ]
            if not spans:
                raise ValueError(f"请先试听并勾选 {local_speaker} 的干净语音片段。")
            profile_dir = Path(item["json"]).parent / ".voiceprint_profiles"
            profile_dir.mkdir(parents=True, exist_ok=True)
            safe_label = "".join(char if char.isalnum() or char in "-_" else "_" for char in local_speaker)
            profile_audio_path = profile_dir / f"{safe_label}.wav"
            normalized_path = Path(str(payload.get("normalized_wav", "")))
            if not normalized_path.is_file():
                normalized_path = profile_dir / "source_normalized.wav"
                convert_to_wav(item["audio"], normalized_path, ffmpeg_bin=load_settings().app.ffmpeg_bin)
            duration = build_profile_wav(normalized_path, spans, profile_audio_path)
            if duration < load_settings().campp.min_profile_seconds:
                raise ValueError(f"{local_speaker} 的有效声纹音频时长不足。")
            settings = load_settings()
            if denoise:
                enhanced_path = profile_dir / f"{safe_label}_denoised.wav"
                subprocess.run([settings.app.ffmpeg_bin, "-y", "-i", str(profile_audio_path), "-af", "afftdn=nr=8", str(enhanced_path)], check=True, capture_output=True)
                profile_audio_path = enhanced_path
            settings.campp.db_dir = item["voiceprints"]
            store = VoiceprintStore(settings.campp, resolve_device(settings.device.preferred, settings.device.allow_cpu_fallback), logging.getLogger(__name__))
            embedding = store.extract_embedding(profile_audio_path)
            profile = {
                "embedding": embedding.tolist(),
                "audio_path": str(profile_audio_path.resolve()),
                "duration_seconds": round(duration, 3),
            }
            payload.setdefault("metadata", {}).setdefault("voiceprint_profiles", {})[local_speaker] = profile
        profile_source = Path(profile["audio_path"])
        if not profile_source.is_file():
            raise ValueError(f"声纹特征音频不存在：{profile_source}")
        import numpy as np

        db_dir = Path(item["voiceprints"])
        db_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = db_dir / "speakers.json"
        with VOICEPRINT_DB_LOCK:
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {"speakers": {}}
            except json.JSONDecodeError as exc:
                raise ValueError(f"声纹库 JSON 格式错误：{metadata_path}") from exc
            speakers = metadata.setdefault("speakers", {})
            index = 1
            while f"speaker_{index:04d}" in speakers:
                index += 1
            speaker_id = f"speaker_{index:04d}"
            profile_dir = db_dir / "profiles"
            profile_dir.mkdir(parents=True, exist_ok=True)
            profile_audio = profile_dir / f"{speaker_id}.wav"
            shutil.copy2(profile_source, profile_audio)
            embedding = np.asarray(profile["embedding"], dtype=np.float32).tolist()
            embedding_path = db_dir / f"{speaker_id}.npy"
            np.save(embedding_path, np.asarray(embedding, dtype=np.float32))
            now = datetime.now().astimezone().isoformat(timespec="seconds")
            speakers[speaker_id] = {
                "speaker_id": speaker_id,
                "speaker_name": name,
                "mark": name,
                "local_speaker_first_seen": local_speaker,
                "embedding": embedding,
                "embedding_path": str(embedding_path.resolve()),
                "profile_audio": str(profile_audio.resolve()),
                "num_samples": 1,
                "created_at": now,
                "updated_at": now,
                "source_files": [str(Path(item["audio"]).resolve())],
            }
            write_text_if_changed(metadata_path, json.dumps(metadata, ensure_ascii=False, indent=2))
        logging.getLogger(__name__).info(
            "已登记新声纹：%s，名称=%s，特征音频=%s，特征数据=%s，库文件=%s",
            speaker_id, name, profile_audio.resolve(), embedding_path.resolve(), metadata_path.resolve(),
        )
        return speaker_id

    @staticmethod
    def _save_marks(item: dict[str, str], decisions, segment_assignments=None, manual_speakers=None, paragraph_edits=None) -> None:
        if not isinstance(decisions, dict):
            raise ValueError("说话人审核数据格式错误。")
        path = Path(item["json"])
        payload = json.loads(path.read_text(encoding="utf-8"))
        current = {segment.get("speaker_label") or segment.get("local_speaker", "") for segment in payload.get("raw_segments", [])}
        if manual_speakers is None:
            manual_speakers = payload.get("manual_speakers", {})
        if not isinstance(manual_speakers, dict):
            raise ValueError("新声纹姓名格式错误。")
        manual = {}
        for label, name in manual_speakers.items():
            if not isinstance(label, str) or not label.startswith("manual_") or not label.removeprefix("manual_").replace("_", "").isalnum() or label in current:
                raise ValueError("新增说话人标识无效。")
            if not isinstance(name, str) or not name.strip():
                raise ValueError("请填写片段新声纹的姓名。")
            manual[label] = name.strip()
        current |= set(manual)
        decisions = {key: dict(value) if isinstance(value, dict) else value for key, value in decisions.items()}
        if not isinstance(segment_assignments, dict):
            raise ValueError("片段归属格式错误。")
        assignments = {}
        raw_segments = payload.get("raw_segments", [])
        for key, label in segment_assignments.items():
            if not str(key).isdigit() or int(key) >= len(raw_segments) or label not in current | {"noise", "overlap", "unassigned"}:
                raise ValueError("片段归属无效。")
            assignments[str(key)] = label
        from FunASRNano.review_annotations import apply_paragraph_edits, SPECIAL_SPEAKERS
        apply_paragraph_edits(payload, {} if paragraph_edits is None else paragraph_edits, assignments)
        payload["segment_assignments"] = assignments
        payload["manual_speakers"] = manual
        for label, name in manual.items():
            value = decisions.setdefault(label, {})
            if not isinstance(value, dict):
                raise ValueError("新声纹审核格式错误。")
            value.update(status="register", mark=name)
            indices = value.get("sample_indices", [])
            if not indices and not payload.get("speaker_review", {}).get(label, {}).get("speaker_id"):
                raise ValueError(f"请至少保留一个 {name} 的干净片段用于登记声纹。")
        # Validate the full request before registering any voiceprint.
        for label, value in decisions.items():
            if label not in current or not isinstance(value, dict):
                continue
            if value.get("status") == "register":
                if not str(value.get("mark", "")).strip():
                    raise ValueError(f"请填写 {label} 的姓名或标记后再登记声纹。")
                indices = value.get("sample_indices", [])
                if not isinstance(indices, list) or any(type(i) is not int or i < 0 or i >= len(raw_segments) or raw_segments[i].get("speech_mode", "single") != "single" or assignments.get(str(i), raw_segments[i].get("speaker_label") or raw_segments[i].get("local_speaker", "")) != label for i in indices):
                    raise ValueError("声纹样本选择无效。")
        clean = {}
        for key, value in decisions.items():
            if key not in current or not isinstance(value, dict):
                continue
            status = value.get("status", "pending")
            if status not in ("pending", "adopt", "reject", "register"):
                raise ValueError(f"无效的声纹审核状态：{status}")
            speaker_id = str(value.get("speaker_id", "")).strip()
            mark = str(value.get("mark", "")).strip()
            if status == "adopt" and speaker_id not in {v["speaker_id"] for v in Handler._voiceprints(item)}:
                raise ValueError(f"声纹库中不存在说话人：{speaker_id}")
            if status == "register":
                if not mark:
                    raise ValueError(f"请填写 {key} 的姓名或标记后再登记声纹。")
                prior = payload.get("speaker_review", {}).get(key, {})
                registered_ids = {v["speaker_id"] for v in Handler._voiceprints(item)}
                if prior.get("status") == "register" and prior.get("speaker_id") in registered_ids:
                    speaker_id = prior["speaker_id"]
                    metadata_path = Path(item["voiceprints"]) / "speakers.json"
                    with VOICEPRINT_DB_LOCK:
                        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                        metadata["speakers"][speaker_id]["speaker_name"] = mark
                        metadata["speakers"][speaker_id]["mark"] = mark
                        write_text_if_changed(metadata_path, json.dumps(metadata, ensure_ascii=False, indent=2))
                else:
                    indices = value.get("sample_indices", [])
                    if not isinstance(indices, list) or any(type(i) is not int or i < 0 for i in indices):
                        raise ValueError("声纹样本选择无效。")
                    speaker_id = Handler._register_voiceprint(item, payload, key, mark, indices, value.get("denoise") is True)
            clean[key] = {"status": status, "speaker_id": speaker_id if status in ("adopt", "register") else "",
                          "mark": mark, "sample_indices": value.get("sample_indices", []), "denoise": value.get("denoise") is True}
        payload["speaker_review"] = clean
        library = {v["speaker_id"]: v for v in Handler._voiceprints(item)}

        def apply_identity(segment, label):
            original_label = segment.get("speaker_label") or segment.get("local_speaker", "")
            prior_label = segment.get("reviewed_speaker_label", original_label)
            segment["reviewed_speaker_label"] = label
            decision = clean.get(label, {})
            if label in SPECIAL_SPEAKERS:
                segment["speaker_id"] = ""
                segment["speaker_name"] = SPECIAL_SPEAKERS[label]
                segment["speaker_similarity"] = None
                segment["speech_mode"] = "overlap" if label == "overlap" else "skip"
                return
            segment["speech_mode"] = "single"
            if decision.get("status") in ("adopt", "register"):
                speaker_id = decision["speaker_id"]
                segment["speaker_id"] = speaker_id
                segment["speaker_name"] = decision.get("mark") or library.get(speaker_id, {}).get("speaker_name", speaker_id)
            elif decision.get("status") == "reject" or label != original_label or prior_label != label:
                segment["speaker_id"] = label
                segment["speaker_name"] = decision.get("mark") or manual.get(label) or label
            elif decision.get("mark"):
                segment["speaker_name"] = decision["mark"]
            if label != original_label:
                segment["speaker_similarity"] = None

        for index, segment in enumerate(raw_segments):
            label = assignments.get(str(index), segment.get("speaker_label") or segment.get("local_speaker", ""))
            apply_identity(segment, label)
        # Split only merged entries whose raw clips now have a different identity.
        # Unaffected entries retain their existing text and timing.
        rebuilt = []
        for segment in payload.get("segments", []):
            source_label = segment.get("speaker_label") or segment.get("local_speaker", "")
            children = [raw for raw in raw_segments
                        if (raw.get("speaker_label") or raw.get("local_speaker", "")) == source_label
                        and float(raw.get("start", 0)) >= float(segment.get("start", 0)) - 0.001
                        and float(raw.get("end", 0)) <= float(segment.get("end", 0)) + 0.001]
            labels = {raw.get("reviewed_speaker_label", source_label) for raw in children}
            if labels == {"noise"}:
                continue
            if len(labels) > 1:
                rebuilt.extend(dict(raw) for raw in children if raw.get("reviewed_speaker_label") != "noise")
            else:
                apply_identity(segment, next(iter(labels), source_label))
                rebuilt.append(segment)
        payload["segments"] = rebuilt
        payload["segment_count"] = len(rebuilt)
        final_segments = payload.get("segments", [])
        stem = path.stem
        txt = []
        srt = []
        for index, segment in enumerate(final_segments, 1):
            speaker = segment.get("speaker_name") or segment.get("speaker_id") or segment.get("speaker_label", "")
            start, end = format_timestamp(float(segment.get("start", 0))), format_timestamp(float(segment.get("end", 0)))
            text = segment.get("text", "")
            txt.extend([str(index), f"{start} --> {end}（{speaker}）" if speaker else f"{start} --> {end}", "", text, ""])
            srt.extend([str(index), f"{start} --> {end}", speaker, text, ""])
        txt_path = path.parent / f"{stem}.txt"
        srt_path = path.parent / f"{stem}.srt"
        from FunASRNano.review_io import publish_review
        publish_review({
            path: json.dumps(payload, ensure_ascii=False, indent=2),
            txt_path: "\n".join(txt).strip() + "\n",
            srt_path: "\n".join(srt).strip() + "\n",
        })
        logging.getLogger(__name__).info(
            "声纹审核已保存：JSON=%s，TXT=%s，SRT=%s",
            path.resolve(), txt_path.resolve(), srt_path.resolve(),
        )


def main() -> int:
    setup_logger(log_level=logging.INFO)
    logger = get_logger(__name__)
    from socketserver import TCPServer
    from tkinter import Button, Label, Tk, messagebox

    TCPServer.allow_reuse_address = True
    server = None
    server_thread = None
    shutdown_thread = None
    closing = False

    root = Tk()
    root.title("CudaVox 音频转写")
    root.geometry("420x220")
    root.resizable(False, False)

    status = Label(root, text="音频识别服务尚未启动", font=("Microsoft YaHei UI", 11))
    status.pack(pady=(28, 18))

    def start_html() -> None:
        nonlocal server, server_thread
        try:
            if server is None or server_thread is None or not server_thread.is_alive():
                if server is not None:
                    server.server_close()
                server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
                server.daemon_threads = True
                server.block_on_close = False
                server_thread = threading.Thread(
                    target=server.serve_forever,
                    name="cudavox-http-server",
                    daemon=True,
                )
                server_thread.start()
            url = f"http://127.0.0.1:{server.server_address[1]}/"
            logger.info("HTML 转写工作台已启动: %s", url)
            status.configure(text=f"工作台已启动：\n{url}")
            opened = webbrowser.open_new(url)
            if not opened:
                messagebox.showinfo("工作台已启动", f"请在浏览器中打开：\n{url}", parent=root)
        except Exception as exc:
            logger.exception("HTML 转写工作台启动失败")
            messagebox.showerror("启动失败", str(exc), parent=root)

    def close_app() -> None:
        nonlocal closing, shutdown_thread
        if closing:
            return
        closing = True
        start_button.configure(state="disabled")
        exit_button.configure(state="disabled")
        status.configure(text="正在关闭本地服务并退出……")

        def shutdown_server() -> None:
            try:
                if server is not None:
                    server.shutdown()
                    server.server_close()
                    if server_thread is not None:
                        server_thread.join(timeout=3)
                logger.info("HTML 转写服务已关闭，应用退出。")
            except Exception:
                logger.exception("关闭 HTML 转写服务时发生错误")

        if server is None:
            root.destroy()
        else:
            shutdown_thread = threading.Thread(
                target=shutdown_server,
                name="cudavox-shutdown",
                daemon=True,
            )
            shutdown_thread.start()

            def finish_exit() -> None:
                if shutdown_thread is not None and shutdown_thread.is_alive():
                    root.after(50, finish_exit)
                else:
                    root.destroy()

            root.after(50, finish_exit)

    start_button = Button(
        root,
        text="启动音频识别 HTML 界面",
        width=28,
        height=2,
        command=start_html,
    )
    start_button.pack(pady=6)
    exit_button = Button(root, text="退出", width=28, command=close_app)
    exit_button.pack(pady=6)
    root.protocol("WM_DELETE_WINDOW", close_app)
    root.after(300, start_html)

    try:
        root.mainloop()
    except KeyboardInterrupt:
        close_app()
    finally:
        if server is not None:
            server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
