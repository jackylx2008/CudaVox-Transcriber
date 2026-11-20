"""连接由外部程序管理的 OpenAI 兼容本地 AI 服务。"""

from __future__ import annotations

import json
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
        try:
            with urllib.request.urlopen(request, timeout=3) as response:
                if response.status >= 400:
                    raise RuntimeError(f"本地 AI 服务健康检查失败: HTTP {response.status}")
        except Exception as exc:
            raise RuntimeError(
                f"外部本地 AI 服务不可用: {self.settings.base_url}。请先由 AI 管理程序启动服务。"
            ) from exc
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
