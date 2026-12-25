"""连接由外部程序管理的 OpenAI 兼容本地 AI 服务。"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from FunASRNano.schemas import LlamaCppSettings


class LlamaCppServerManager:
    """保留旧类名以兼容调用方；只探测外部服务，不管理其进程。"""

    def __init__(self, settings: LlamaCppSettings, logger, project_root=None) -> None:
        self.settings = settings
        self.logger = logger

    def ensure_server(self) -> None:
        """确认外部服务可访问；不会启动或停止任何进程。"""
        headers = {"Authorization": f"Bearer {self.settings.api_key}"} if self.settings.api_key else {}
        request = urllib.request.Request(self._health_url(), headers=headers)
        for attempt in range(1, 4):
            try:
                with urllib.request.urlopen(request, timeout=15):
                    break
            except OSError as exc:
                retry = True
                reason = str(exc)
                if isinstance(exc, urllib.error.HTTPError):
                    exc.close()
                    retry = exc.code in (408, 429, 500, 502, 503, 504)
                    if exc.code in (401, 403):
                        reason = f"HTTP {exc.code}，请核对 API 密钥"
                    elif exc.code == 503:
                        reason = "HTTP 503，请确认 LocalAiBridge 已切换到文字模型"
                elif isinstance(exc, TimeoutError):
                    reason = "等待超过 15 秒"
                self.logger.warning("AI 健康检查 %s 第 %d 次失败：%s", request.full_url, attempt, exc)
                if not retry or attempt == 3:
                    raise RuntimeError(f"健康检查失败（{request.full_url}）：{reason}") from exc
                time.sleep(attempt * 2)
        self.logger.info("已连接外部本地 AI 服务: %s", self.settings.base_url)

    def shutdown_started_server(self) -> None:
        """兼容旧调用；外部 AI 服务的生命周期由其管理程序负责。"""

    def _health_url(self) -> str:
        base = self.settings.base_url.rstrip("/")
        return base[:-3] + "/health" if base.endswith("/v1") else base + "/health"

    @staticmethod
    def _request_json(url: str, timeout: int, api_key: str = "") -> Any:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
