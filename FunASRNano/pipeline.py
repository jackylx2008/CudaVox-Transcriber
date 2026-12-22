"""Main transcription pipeline."""

from __future__ import annotations

import logging
import shutil
import subprocess
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from logging_config import get_logger, setup_logger

from FunASRNano.asr import create_asr_backend
from FunASRNano.audio import (
    build_profile_wav,
    convert_to_wav,
    ensure_dir,
    extract_wav_segment,
)
from FunASRNano.llamacpp_runtime import LlamaCppServerManager
from FunASRNano.pyannote_service import PyannoteDiarizer
from FunASRNano.qwen_text_service import QwenTextProcessor
from FunASRNano.runtime import resolve_device
from FunASRNano.schemas import Settings, TranscriptDocument, TranscriptSegment
from FunASRNano.transcript_io import write_transcript_outputs
from FunASRNano.voiceprint_service import VoiceprintStore


class CudaVoxPipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        level = getattr(logging, settings.app.log_level.upper(), logging.INFO)
        setup_logger(log_level=level, entry_name="main")
        self.logger = get_logger(__name__)
        self.device = resolve_device(
            settings.device.preferred,
            settings.device.allow_cpu_fallback,
        )
        self.logger.info(
            "Pipeline 初始化完成: device=%s, output_dir=%s, temp_dir=%s",
            self.device,
            Path(settings.app.output_dir).resolve(),
            Path(settings.app.temp_dir).resolve(),
        )

        self.diarizer = PyannoteDiarizer(settings.pyannote, self.device, self.logger)
        self.asr_backend = create_asr_backend(settings, self.device, self.logger)
        self.llamacpp_server = LlamaCppServerManager(
            settings.llamacpp,
            self.logger,
            project_root=Path.cwd(),
        )
        self.text_processor = QwenTextProcessor(
            settings.qwen_text,
            self.logger,
            server_manager=self.llamacpp_server,
        )
        self.voiceprints = VoiceprintStore(settings.campp, self.device, self.logger)
        self.progress_callback = None
        self.text_processor.progress_callback = self._notify_progress

    def _notify_progress(
        self,
        stage: str,
        message: str,
        details: dict | None = None,
        **extra_details,
    ) -> None:
        if self.progress_callback is not None:
            self.progress_callback(stage, message, {**(details or {}), **extra_details})

    def _probe_duration(self, input_file: Path) -> float | None:
        ffmpeg_path = self.settings.app.ffmpeg_bin
        ffprobe = Path(ffmpeg_path).with_name("ffprobe.exe" if ffmpeg_path.lower().endswith(".exe") else "ffprobe")
        command = str(ffprobe) if ffprobe.is_absolute() or ffprobe.parent != Path(".") else "ffprobe"
        try:
            result = subprocess.run(
                [command, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(input_file)],
                check=True, capture_output=True, text=True, timeout=15,
            )
            return float(result.stdout.strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            return None

    @staticmethod
    def _gpu_memory() -> dict[str, float | None]:
        try:
            import torch
            if torch.cuda.is_available():
                total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
                reserved = torch.cuda.memory_reserved(torch.cuda.current_device())
                return {"used_gb": round(reserved / (1024 ** 3), 2), "total_gb": round(total / (1024 ** 3), 2)}
        except Exception:
            pass
        return {"used_gb": None, "total_gb": None}

    def process_file(self, input_path: str | Path) -> dict[str, str]:
        input_file = Path(input_path)
        stem = input_file.stem
        output_dir = ensure_dir(Path(self.settings.app.output_dir) / stem)
        temp_dir = ensure_dir(Path(self.settings.app.temp_dir) / stem)
        normalized_wav = temp_dir / f"{stem}_normalized.wav"

        self.logger.info("开始处理: %s", input_file)
        duration = self._probe_duration(input_file)
        self._notify_progress("audio", "已识别到音频", file=input_file.name, duration_seconds=duration)
        preprocess_started = time.perf_counter()
        self._notify_progress("preprocess", "正在进行音频预处理", file=input_file.name)
        self.logger.debug("输出目录: %s, 临时目录: %s", output_dir.resolve(), temp_dir.resolve())
        convert_to_wav(
            input_file,
            normalized_wav,
            ffmpeg_bin=self.settings.app.ffmpeg_bin,
        )
        preprocess_seconds = time.perf_counter() - preprocess_started
        self._notify_progress(
            "preprocess_done", "音频预处理完成", file=input_file.name,
            elapsed_seconds=round(preprocess_seconds, 1), duration_seconds=duration,
        )

        diarization_started = time.perf_counter()
        self._notify_progress("diarization", "正在识别说话人", file=input_file.name)
        segments = self.diarizer.diarize(normalized_wav)
        self.logger.info("说话人分离完成: %s 个片段", len(segments))
        self._notify_progress(
            "diarization_done", f"说话人识别完成，得到 {len(segments)} 个片段",
            file=input_file.name, segments=len(segments),
            elapsed_seconds=round(time.perf_counter() - diarization_started, 1),
        )
        for index, segment in enumerate(segments, start=1):
            speaker_label = segment.speaker_label or f"speaker_{index:04d}"
            segment_path = temp_dir / f"segment_{index:04d}_{speaker_label}.wav"
            extract_wav_segment(normalized_wav, segment.start, segment.end, segment_path)
            segment.segment_audio_path = str(segment_path)

        voiceprint_started = time.perf_counter()
        self._notify_progress("voiceprint", "正在匹配本录音中的说话人声纹", file=input_file.name, speakers=len({segment.speaker_label for segment in segments}))
        identities, voiceprint_recommendations, voiceprint_profiles = self._resolve_voiceprints(
            normalized_wav=normalized_wav,
            segments=segments,
            temp_dir=temp_dir,
            output_dir=output_dir,
            source_file=input_file.name,
        )
        self._notify_progress(
            "voiceprint_done", f"声纹匹配完成，当前录音涉及 {len(identities)} 位说话人",
            file=input_file.name, speakers=len(identities),
            elapsed_seconds=round(time.perf_counter() - voiceprint_started, 1),
        )

        segment_total = len(segments)
        backend_name = "FunASR" if self.asr_backend.name == "funasr" else "SenseVoice"
        self._notify_progress("asr_start", f"开始 {backend_name} 音频转写", file=input_file.name, total=segment_total, completed=0, percent=0, gpu=self._gpu_memory())
        self._notify_progress("asr_loading", f"正在加载 {backend_name} 模型，首次加载可能较慢", file=input_file.name)
        if segment_total:
            self.asr_backend.prepare()
        asr_started = time.perf_counter()
        for segment_index, segment in enumerate(segments, start=1):
            self._notify_progress(
                "asr_segment", f"正在转写第 {segment_index}/{segment_total} 个片段",
                file=input_file.name, current=segment_index,
                segment_start=segment.start, segment_end=segment.end,
                elapsed_seconds=round(time.perf_counter() - asr_started, 1),
            )
            speaker_label = segment.speaker_label
            identity = identities.get(speaker_label)
            if identity is None:
                identity = self.voiceprints.create_transient_identity(speaker_label)

            if segment.segment_audio_path:
                segment.raw_text = self.asr_backend.transcribe(segment.segment_audio_path)
                segment.text = segment.raw_text
            self._notify_progress(
                "asr_progress", f"已完成 {segment_index}/{segment_total}",
                file=input_file.name, completed=segment_index, total=segment_total,
                percent=round(segment_index * 100 / max(segment_total, 1), 1),
                gpu=self._gpu_memory(), elapsed_seconds=round(time.perf_counter() - asr_started, 1),
                remaining_seconds=round((time.perf_counter() - asr_started) / segment_index * (segment_total - segment_index), 1),
            )
            segment.speaker_id = identity.speaker_id
            segment.speaker_name = identity.speaker_name
            segment.speaker_similarity = identity.similarity

        self._notify_progress("asr_done", "音频转写完成，正在整理文本并保存结果", completed=segment_total, total=segment_total, percent=100, elapsed_seconds=round(time.perf_counter() - asr_started, 1), remaining_seconds=0)
        raw_segments = [replace(segment) for segment in segments]
        merged_segments = self._merge_segments(segments)
        try:
            self.text_processor.cleanup_segments(merged_segments)
            summary = self.text_processor.summarize(merged_segments)
            structured = self.text_processor.structured_output(merged_segments)
        finally:
            self.text_processor.shutdown()
        self.logger.info(
            "文本合并完成: 原始片段=%s, 合并后片段=%s",
            len(raw_segments),
            len(merged_segments),
        )
        metadata = {
            "workflow": "diarization_transcription",
            "merge_gap_seconds": self.settings.pipeline.merge_gap_seconds,
            "asr_backend": self.asr_backend.name,
            "asr_model": self.asr_backend.model_name,
            "text_model": self.settings.qwen_text.model,
            "qwen_text_enabled": self.settings.qwen_text.enabled,
            "qwen_segment_cleanup_enabled": (
                self.settings.qwen_text.enabled
                and self.settings.qwen_text.enable_segment_cleanup
            ),
            "qwen_summary_enabled": (
                self.settings.qwen_text.enabled
                and self.settings.qwen_text.enable_summary
            ),
            "qwen_structured_output_enabled": (
                self.settings.qwen_text.enabled
                and self.settings.qwen_text.enable_structured_output
            ),
            "raw_segment_count": len(raw_segments),
            "output_segment_count": len(merged_segments),
            "voiceprint_recommendations": voiceprint_recommendations,
            "voiceprint_profiles": voiceprint_profiles,
        }
        if summary:
            metadata["summary"] = summary
        if structured:
            metadata["structured"] = structured
        transcript = TranscriptDocument(
            input_file=str(input_file.resolve()),
            normalized_wav=str(normalized_wav.resolve()),
            device=self.device,
            segments=merged_segments,
            raw_segments=raw_segments,
            metadata=metadata,
        )
        written_files = write_transcript_outputs(
            document=transcript,
            output_dir=output_dir,
            output_stem=input_file.stem,
            settings=self.settings.output,
            logger=self.logger,
        )
        self._notify_progress("file_done", f"当前音频处理完成：{input_file.name}", file=input_file.name, outputs=list(written_files.values()))

        if self.settings.app.cleanup_temp:
            shutil.rmtree(temp_dir, ignore_errors=True)
            self.logger.debug("已清理临时目录: %s", temp_dir.resolve())
        else:
            self.logger.info("保留临时目录: %s", temp_dir.resolve())

        self.logger.info("处理完成: %s", input_file)
        return written_files

    def _resolve_voiceprints(
        self,
        normalized_wav: Path,
        segments: list[TranscriptSegment],
        temp_dir: Path,
        output_dir: Path,
        source_file: str,
    ):
        grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for segment in segments:
            grouped[segment.speaker_label].append((segment.start, segment.end))

        self.logger.info("等待人工审核声纹归属，本地说话人数=%s", len(grouped))
        identities = {}
        recommendations = {}
        profiles = {}
        for speaker_label in grouped:
            profile_dir = ensure_dir(output_dir / ".voiceprint_profiles")
            safe_label = "".join(char if char.isalnum() or char in "-_" else "_" for char in speaker_label)
            profile_path = profile_dir / f"{safe_label}.wav"
            profile_seconds = build_profile_wav(
                normalized_wav,
                grouped[speaker_label],
                profile_path,
            )
            if profile_seconds > 0:
                embedding = self.voiceprints.extract_embedding(profile_path)
                recommendations[speaker_label] = self.voiceprints.recommend_matches(embedding)
                profiles[speaker_label] = {
                    "embedding": embedding.tolist(),
                    "audio_path": str(profile_path.resolve()),
                    "duration_seconds": round(profile_seconds, 3),
                }
            else:
                recommendations[speaker_label] = []
            # Keep the detected identity local until a person confirms a recommendation.
            identities[speaker_label] = self.voiceprints.create_transient_identity(speaker_label)
        return identities, recommendations, profiles

    def _merge_segments(
        self,
        segments: list[TranscriptSegment],
    ) -> list[TranscriptSegment]:
        if not segments:
            self.logger.warning("没有可合并的片段。")
            return []

        merged: list[TranscriptSegment] = []
        for current in sorted(segments, key=lambda item: (item.start, item.end)):
            segment = replace(current)
            if not merged:
                merged.append(segment)
                continue

            previous = merged[-1]
            gap = segment.start - previous.end
            if (
                self._speaker_key(previous) == self._speaker_key(segment)
                and gap <= self.settings.pipeline.merge_gap_seconds
            ):
                previous.end = segment.end
                previous.text = self._join_text(previous.text, segment.text)
                previous.raw_text = self._join_text(previous.raw_text, segment.raw_text)
                if previous.speaker_similarity is None:
                    previous.speaker_similarity = segment.speaker_similarity
                continue

            merged.append(segment)

        return merged

    @staticmethod
    def _join_text(left: str, right: str) -> str:
        left = left.strip()
        right = right.strip()
        if not left:
            return right
        if not right:
            return left
        return f"{left}{right}"

    @staticmethod
    def _speaker_key(segment: TranscriptSegment) -> tuple[str, str, str]:
        return (
            segment.speaker_id,
            segment.speaker_name,
            segment.speaker_label,
        )
