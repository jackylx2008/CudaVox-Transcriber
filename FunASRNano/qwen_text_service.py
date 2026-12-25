"""Qwen text post-processing service."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from FunASRNano.llamacpp_runtime import LlamaCppServerManager
from FunASRNano.schemas import QwenTextSettings, TranscriptSegment


FIELDS = ("topics", "decisions", "action_items", "open_questions", "risks")


def valid_structured_output(value) -> bool:
    return isinstance(value, dict) and all(isinstance(value.get(key), list) for key in FIELDS)


class QwenTextProcessor:
    def __init__(
        self,
        settings: QwenTextSettings,
        logger,
        server_manager: LlamaCppServerManager | None = None,
    ) -> None:
        self.settings = settings
        self.logger = logger
        self.server_manager = server_manager
        self._server_checked = False
        self.progress_callback = None

    def _notify_progress(self, stage: str, message: str) -> None:
        if self.progress_callback is not None:
            self.progress_callback(stage, message, {})

    def _report_error(self, task: str, exc: Exception) -> None:
        self._server_checked = False
        message = f"本地 AI {task}失败，保留转写文本。{exc}"
        self.logger.warning("%s [%s] %s", self.settings.model, type(exc).__name__, message)
        self._notify_progress("external_ai_error", message)

    def shutdown(self) -> None:
        if self.server_manager is not None:
            self.server_manager.shutdown_started_server()
        self._server_checked = False

    def cleanup_segments(self, segments: list[TranscriptSegment]) -> None:
        if not self.settings.enabled or not self.settings.enable_segment_cleanup:
            return

        for segment in segments:
            raw_text = segment.text.strip()
            if not raw_text:
                continue
            try:
                cleaned = self._chat(
                    prompt=f"{self.settings.cleanup_prompt.strip()}\n\n{raw_text}",
                    max_tokens=self.settings.segment_cleanup_max_tokens,
                ).strip()
            except Exception as exc:
                self._report_error("片段整理", exc)
                continue
            if cleaned:
                segment.text = cleaned

    def summarize(self, segments: list[TranscriptSegment]) -> str:
        if not self.settings.enabled or not self.settings.enable_summary:
            return ""

        transcript = self._build_transcript_text(segments)
        if not transcript:
            return ""

        try:
            return self._chat(
                prompt=f"{self.settings.summary_prompt.strip()}\n\n{transcript}",
                max_tokens=self.settings.summary_max_tokens,
            ).strip()
        except Exception as exc:
            self._report_error("摘要", exc)
            return ""

    def structured_output(self, segments: list[TranscriptSegment]) -> Any:
        if not self.settings.enabled or not self.settings.enable_structured_output:
            return None

        transcript = self._build_transcript_text(segments)
        if not transcript:
            return None

        try:
            raw_text = self._chat(
                prompt=f"{self.settings.structured_prompt.strip()} 仅返回 JSON 对象，五个字段均为数组，无内容时用 []。\n\n{transcript}",
                max_tokens=self.settings.structured_max_tokens,
            ).strip()
        except Exception as exc:
            self._report_error("结构化输出", exc)
            return None

        try:
            body = raw_text
            if body.startswith("```") and body.endswith("```"):
                body = body.partition("\n")[2][:-3].strip()
            result = json.loads(body)
            if not valid_structured_output(result):
                raise ValueError("返回的 JSON 缺少必需的数组字段")
            return result
        except ValueError as exc:
            self._report_error("结构化解析", exc)
            return {"raw": raw_text}

    def _build_transcript_text(self, segments: list[TranscriptSegment]) -> str:
        lines: list[str] = []
        for segment in segments:
            text = segment.text.strip()
            if not text:
                continue
            speaker = segment.speaker_name or segment.speaker_id or segment.speaker_label
            prefix = f"{speaker}: " if speaker else ""
            lines.append(f"{prefix}{text}")

        transcript = "\n".join(lines).strip()
        if len(transcript) > self.settings.summary_input_max_chars:
            return transcript[: self.settings.summary_input_max_chars]
        return transcript

    def _chat(self, prompt: str, max_tokens: int) -> str:
        self._notify_progress("external_ai_connect", "正在连接外部本地 AI 服务")
        self._ensure_server()
        self._notify_progress("external_ai", "已连接外部本地 AI 服务，正在处理文本")
        payload = {
            "model": self.settings.model,
            "temperature": self.settings.temperature,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self._url("chat/completions"),
            data=data,
            headers={
                **self._headers(),
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request,
                timeout=self.settings.request_timeout_seconds,
            ) as response:
                response_body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            exc.close()
            raise RuntimeError(f"推理请求返回 HTTP {exc.code} {exc.reason}") from exc
        except TimeoutError as exc:
            raise RuntimeError(f"推理等待超过 {self.settings.request_timeout_seconds} 秒") from exc

        content = self._extract_message_content(json.loads(response_body))
        if not content.strip():
            raise ValueError("模型返回空文本")
        self._notify_progress("external_ai_done", "本地 AI 已返回文本")
        return content

    def _headers(self) -> dict[str, str]:
        if not self.settings.api_key:
            return {}
        return {"Authorization": f"Bearer {self.settings.api_key}"}

    def _url(self, endpoint: str) -> str:
        return f"{self.settings.base_url.rstrip('/')}/{endpoint.lstrip('/')}"

    def _ensure_server(self) -> None:
        if self._server_checked or self.server_manager is None:
            return
        self.server_manager.ensure_server()
        self._server_checked = True

    @staticmethod
    def _extract_message_content(payload: Any) -> str:
        if isinstance(payload, dict):
            choices = payload.get("choices")
            if isinstance(choices, list) and choices:
                first_choice = choices[0]
                if isinstance(first_choice, dict):
                    message = first_choice.get("message")
                    if isinstance(message, dict):
                        content = message.get("content")
                        if isinstance(content, str):
                            return content
                    text = first_choice.get("text")
                    if isinstance(text, str):
                        return text
            text = payload.get("text")
            if isinstance(text, str):
                return text
        if isinstance(payload, str):
            return payload
        return ""
