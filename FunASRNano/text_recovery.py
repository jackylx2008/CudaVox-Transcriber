"""Resume structured text output from saved transcripts without loading audio models."""

from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from FunASRNano.llamacpp_runtime import LlamaCppServerManager
from FunASRNano.qwen_text_service import QwenTextProcessor
from FunASRNano.schemas import Settings, TranscriptSegment


FIELDS = ("topics", "decisions", "action_items", "open_questions", "risks")


def _valid_result(value) -> bool:
    return isinstance(value, dict) and all(isinstance(value.get(key), list) for key in FIELDS)


def _write_json(path: Path, value: dict) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def recover_structured_output(json_path: str | Path, settings: Settings, logger, progress_callback=None) -> dict:
    """Process all saved text, checkpoint each chunk, and only update metadata on success."""
    path = Path(json_path).resolve()
    original = path.read_bytes()
    document = json.loads(original.decode("utf-8"))
    metadata = document.setdefault("metadata", {})
    if _valid_result(metadata.get("structured")):
        return {"status": "already_complete", "json": str(path)}
    lines = []
    for segment in document.get("segments", []):
        text = segment.get("text", "").strip()
        if text:
            speaker = segment.get("speaker_name") or segment.get("speaker_id") or segment.get("speaker_label")
            lines.append(f"{speaker}: {text}" if speaker else text)
    transcript = "\n".join(lines)
    if not transcript:
        raise ValueError("已保存的 JSON 没有可继续处理的转写文本。")
    limit = settings.qwen_text.summary_input_max_chars
    if limit < 1:
        raise ValueError("文本处理输入长度必须大于 0。")
    # Cover the entire recording rather than silently keeping only its beginning.
    chunks = [transcript[start:start + limit] for start in range(0, len(transcript), limit)]
    options = replace(
        settings.qwen_text, enabled=True, enable_structured_output=True,
        structured_prompt=settings.qwen_text.structured_prompt + "\n所有字段必须为数组。只输出合法 JSON，不要输出 Markdown 或思考过程。",
    )
    fingerprint = sha256(json.dumps({
        "text": transcript, "limit": limit, "model": options.model,
        "prompt": options.structured_prompt, "max_tokens": options.structured_max_tokens,
    }, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    checkpoint = path.with_name(f".{path.stem}.structured-recovery.json")
    state = {"fingerprint": fingerprint, "results": []}
    if checkpoint.exists():
        cached = json.loads(checkpoint.read_text(encoding="utf-8"))
        if cached.get("fingerprint") == fingerprint:
            if not isinstance(cached.get("results"), list) or len(cached["results"]) > len(chunks) or not all(_valid_result(result) for result in cached["results"]):
                raise ValueError("结构化输出检查点内容无效，已保留原始转写。")
            state = cached
    manager = LlamaCppServerManager(settings.llamacpp, logger)
    processor = QwenTextProcessor(options, logger, server_manager=manager)
    processor.progress_callback = progress_callback
    try:
        if len(state["results"]) < len(chunks):
            manager.ensure_server()
        for index in range(len(state["results"]), len(chunks)):
            message = f"继续结构化输出：第 {index + 1}/{len(chunks)} 部分（复用已保存转写）"
            logger.info(message)
            if progress_callback:
                progress_callback("external_ai_retry", message, {})
            result = processor.structured_output([TranscriptSegment(start=0, end=0, text=chunks[index])])
            if not _valid_result(result):
                raise RuntimeError("结构化输出未返回完整 JSON 数组字段；已保留转写和此前完成的文本部分，请检查 AI 服务日志。")
            state["results"].append(result)
            _write_json(checkpoint, state)
    finally:
        processor.shutdown()
    structured = {key: [] for key in FIELDS}
    for result in state["results"]:
        for key in FIELDS:
            for item in result[key]:
                if item not in structured[key]:
                    structured[key].append(item)
    metadata["structured"] = structured
    metadata["text_model"] = options.model
    metadata["qwen_text_enabled"] = True
    metadata["qwen_structured_output_enabled"] = True
    metadata["structured_recovery"] = {
        "completed_at": datetime.now(timezone.utc).isoformat(), "chunks": len(chunks),
        "input_characters": len(transcript), "source": "saved_transcript",
    }
    if path.read_bytes() != original:
        raise RuntimeError("转写结果在文本处理期间发生修改，已保留检查点，请重新继续以免覆盖人工审核。")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    backup = path.with_name(f"{path.name}.before-structured-{stamp}.bak")
    backup.write_bytes(original)
    _write_json(path, document)
    logger.info("结构化输出已补写，原始转写与 TXT/SRT 保持不变：%s", path)
    return {"status": "complete", "json": str(path), "backup": str(backup), "chunks": len(chunks)}
