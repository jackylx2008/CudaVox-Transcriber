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
import threading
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

ROOT = Path(__file__).resolve().parent
UI = ROOT / "web" / "index.html"
LOGS: list[str] = []
UI_EVENTS: list[dict] = []
LOG_LOCK = threading.Lock()
JOB = {"running": False, "error": "", "done": 0, "total": 0}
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
        if self.path.startswith("/api/logs"):
            try:
                after = int(self.path.split("after=", 1)[1]) if "after=" in self.path else 0
            except ValueError:
                after = 0
            with LOG_LOCK:
                payload = json.dumps({"events": UI_EVENTS[after:], "count": len(UI_EVENTS), "job": JOB}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_error(404)

    def do_POST(self):
        if self.path in ("/api/select-files", "/api/select-folder", "/api/select-output"):
            root = Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            if self.path.endswith("select-files"):
                selection = filedialog.askopenfilenames(title="选择音频文件", filetypes=[("音频文件", "*.wav *.mp3 *.m4a *.flac *.aac *.ogg"), ("所有文件", "*.*")])
                value = list(selection)
            else:
                selection = filedialog.askdirectory(title="选择音频文件夹" if self.path.endswith("select-folder") else "选择输出文件夹")
                value = selection or ""
            root.destroy()
            self._json_response({"selection": value})
            return
        if self.path == "/api/review/save":
            try:
                size = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(size).decode("utf-8"))
                item = self._find_item(str(data.get("id", "")))
                if item is None:
                    raise ValueError("当前任务中没有找到这条音频记录。")
                self._save_marks(item, data.get("decisions", {}))
                self._json_response({"saved": True})
            except Exception as exc:
                self._json_response({"error": str(exc)}, status=400)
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
            JOB.update(running=True, error="", done=0, total=0, stage="等待处理", completed=0, segments=0, percent=0, gpu={})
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
                pipeline.logger.info("任务进度：%s/%s，处理 %s", JOB['done'] + 1, len(files), path)
                result = pipeline.process_file(path)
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
            JOB["error"] = str(exc)
            logging.getLogger(__name__).exception("HTML 转写任务失败")
        finally:
            JOB["running"] = False

    def _json_response(self, value, status=200):
        payload = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    @staticmethod
    def _record_progress(stage: str, message: str, details: dict) -> None:
        now = datetime.now()
        event = {"time": now.strftime("%Y-%m-%d %H:%M:%S"), "stage": stage, "message": message, **details}
        with LOG_LOCK:
            UI_EVENTS.append(event)
            if len(UI_EVENTS) > 3000:
                del UI_EVENTS[:500]
            JOB["stage"] = message
            if stage == "asr_start":
                JOB.update(completed=0, segments=details.get("total", 0), percent=0, gpu=details.get("gpu", {}))
            elif stage == "asr_progress":
                JOB.update(completed=details.get("completed", 0), segments=details.get("total", 0), percent=details.get("percent", 0), gpu=details.get("gpu", {}))

    @staticmethod
    def _find_item(item_id: str):
        with LOG_LOCK:
            current = next((dict(item) for item in CURRENT_ITEMS if item["id"] == item_id), None)
        return current or dict(_load_recording_index().get(item_id, {})) or None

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
            for segment in payload.get("raw_segments", []):
                label = segment.get("speaker_label") or segment.get("local_speaker") or ""
                if not label:
                    continue
                info = speakers.setdefault(label, {"speaker": label, "samples": []})
                if len(info["samples"]) < 3:
                    info["samples"].append({"start": segment.get("start", 0), "end": segment.get("end", 0), "text": segment.get("text", "")})
            result.append({"id": item["id"], "name": Path(item["audio"]).name, "audio": item["audio"], "speakers": list(speakers.values()), "decisions": payload.get("speaker_review", {})})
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
    def _save_marks(item: dict[str, str], decisions) -> None:
        if not isinstance(decisions, dict):
            raise ValueError("说话人审核数据格式错误。")
        path = Path(item["json"])
        payload = json.loads(path.read_text(encoding="utf-8"))
        current = {segment.get("speaker_label") or segment.get("local_speaker", "") for segment in payload.get("raw_segments", [])}
        clean = {}
        for key, value in decisions.items():
            if key not in current or not isinstance(value, dict):
                continue
            status = value.get("status", "pending")
            if status not in ("pending", "adopt", "reject"):
                raise ValueError(f"无效的声纹审核状态：{status}")
            speaker_id = str(value.get("speaker_id", "")).strip()
            if status == "adopt" and speaker_id not in {v["speaker_id"] for v in Handler._voiceprints(item)}:
                raise ValueError(f"声纹库中不存在说话人：{speaker_id}")
            clean[key] = {"status": status, "speaker_id": speaker_id if status == "adopt" else "",
                          "mark": str(value.get("mark", "")).strip()}
        payload["speaker_review"] = clean
        for collection in ("segments", "raw_segments"):
            for segment in payload.get(collection, []):
                label = segment.get("speaker_label") or segment.get("local_speaker", "")
                decision = clean.get(label, {})
                if decision.get("status") == "adopt":
                    found = next((v for v in Handler._voiceprints(item) if v["speaker_id"] == decision["speaker_id"]), None)
                    segment["speaker_id"] = decision["speaker_id"]
                    segment["speaker_name"] = found["speaker_name"] if found else decision["speaker_id"]
                elif decision.get("status") == "reject":
                    segment["speaker_id"] = label
                    segment["speaker_name"] = decision.get("mark") or label
                elif decision.get("mark"):
                    segment["speaker_name"] = decision["mark"]
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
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
        (path.parent / f"{stem}.txt").write_text("\n".join(txt).strip() + "\n", encoding="utf-8")
        (path.parent / f"{stem}.srt").write_text("\n".join(srt).strip() + "\n", encoding="utf-8")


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
