"""pyannote speaker diarization service."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

from FunASRNano.schemas import PyannoteSettings, TranscriptSegment


class PyannoteDiarizer:
    def __init__(self, settings: PyannoteSettings, device: str, logger) -> None:
        self.settings = settings
        self.device = device
        self.logger = logger
        self._pipeline: Any | None = None

    @property
    def pipeline(self) -> Any:
        if self._pipeline is None:
            self._load()
        return self._pipeline

    def _load(self) -> None:
        if not self.settings.token:
            raise RuntimeError(
                "pyannote 需要 Hugging Face token。请在 common.env 中填写 HUGGINGFACE_TOKEN，"
                "并先接受 pyannote/speaker-diarization-community-1 的使用条款。"
            )

        import torch

        # We preload waveform tensors with soundfile, so pyannote's optional
        # torchcodec decoder is never used in this pipeline.
        warnings.filterwarnings(
            "ignore",
            message=r"\ntorchcodec is not installed correctly so built-in audio decoding will fail\..*",
            category=UserWarning,
        )
        from pyannote.audio import Pipeline

        self.logger.info("加载 pyannote 模型: %s", self.settings.model)
        self._pipeline = Pipeline.from_pretrained(
            self.settings.model,
            token=self.settings.token,
        )
        pipeline = self._pipeline
        if pipeline is None:
            raise RuntimeError("pyannote pipeline 初始化失败。")
        pipeline.to(torch.device(self.device))

    @staticmethod
    def _build_audio_input(audio_path: str | Path):
        import soundfile as sf
        import torch

        waveform, sample_rate = sf.read(
            str(audio_path),
            dtype="float32",
            always_2d=True,
        )
        tensor = torch.from_numpy(waveform.T)
        return {
            "waveform": tensor,
            "sample_rate": sample_rate,
            "uri": Path(audio_path).stem,
        }

    @staticmethod
    def _audio_duration_seconds(pipeline_input) -> float:
        waveform = pipeline_input["waveform"]
        sample_rate = pipeline_input["sample_rate"]
        return float(waveform.shape[-1]) / float(sample_rate)

    def diarize(self, audio_path: str | Path) -> list[TranscriptSegment]:
        kwargs = {}
        if self.settings.num_speakers is not None:
            kwargs["num_speakers"] = self.settings.num_speakers
        if self.settings.min_speakers is not None:
            kwargs["min_speakers"] = self.settings.min_speakers
        if self.settings.max_speakers is not None:
            kwargs["max_speakers"] = self.settings.max_speakers

        self.logger.info("开始说话人分离: %s", Path(audio_path).resolve())
        self.logger.debug("pyannote 参数: %s", kwargs or "default")
        pipeline_input = self._build_audio_input(audio_path)
        self.logger.debug(
            "已将音频预加载到内存供 pyannote 使用: uri=%s, sample_rate=%s, shape=%s",
            pipeline_input["uri"],
            pipeline_input["sample_rate"],
            tuple(pipeline_input["waveform"].shape),
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=(
                    r"TensorFloat-32 \(TF32\) has been disabled as it might lead "
                    r"to reproducibility issues and lower accuracy\..*"
                ),
            )
            warnings.filterwarnings(
                "ignore",
                message=r"std\(\): degrees of freedom is <= 0\..*",
                category=UserWarning,
            )
            pipeline = self.pipeline
            result = pipeline(pipeline_input, **kwargs)
        annotation = (
            getattr(result, "exclusive_speaker_diarization", None)
            or getattr(result, "speaker_diarization", None)
            or result
        )
        if not hasattr(annotation, "itertracks"):
            duration = self._audio_duration_seconds(pipeline_input)
            self.logger.warning(
                "pyannote 未返回标准分段结果，改用整段音频作为单说话人片段: duration=%.3fs",
                duration,
            )
            return [
                TranscriptSegment(
                    start=0.0,
                    end=round(duration, 3),
                    speaker_label="SPEAKER_00",
                    source="diarization_fallback",
                )
            ]

        segments: list[TranscriptSegment] = []
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            start = round(float(turn.start), 3)
            end = round(float(turn.end), 3)
            if end - start < self.settings.min_segment_seconds:
                self.logger.debug(
                    "跳过过短片段: speaker=%s, start=%.3f, end=%.3f",
                    speaker,
                    start,
                    end,
                )
                continue
            segments.append(
                TranscriptSegment(
                    start=start,
                    end=end,
                    speaker_label=str(speaker),
                    source="diarization",
                )
            )

        if not segments:
            raise RuntimeError("pyannote 没有检测到有效说话人片段。")

        self.logger.info("pyannote 检测到 %s 个说话片段", len(segments))
        return sorted(segments, key=lambda item: (item.start, item.end))
