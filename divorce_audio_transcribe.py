"""Targeted entrypoint for transcribing audio under divorce_audio.env PATH."""

from __future__ import annotations

import argparse
import logging
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

from logging_config import get_logger, setup_logger

from FunASRNano.audio import resolve_audio_files
from FunASRNano.config import load_settings
from FunASRNano.pipeline import CudaVoxPipeline

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_FILE = PROJECT_ROOT / "config.yaml"
DEFAULT_COMMON_ENV_FILE = PROJECT_ROOT / "common.env"
DEFAULT_TARGET_ENV_FILE = PROJECT_ROOT / "divorce_audio.env"
WORK_DIR_NAME = ".cudavox_divorce"
VOICEPRINT_DIR_NAME = "voiceprints"
VOICEPRINT_NAME_MAP_FILE_NAME = "voiceprint_name_map.env"
SRT_TEXT_SKILLS_FILE_NAME = "srt_text_skills.env"
SRT_SUFFIX = "_字幕"
SRT_TIMECODE_LINE_PATTERN = re.compile(
    r"^\s*\d{2}:\d{2}:\d{2},\d{3}\s*-->\s*\d{2}:\d{2}:\d{2},\d{3}\s*$"
)
SRT_LINE_ENDING_PATTERN = re.compile(r"(\r\n|\n|\r)$")
CHILD_GIRL_PRONOUN_PATTERN = re.compile(r"(?<!其)他(?!们|人)")
DEFAULT_SRT_NAME_REPLACEMENTS = {
    "子非": "訾非",
    "子飞": "訾非",
}
DEFAULT_CHILD_GIRL_KEYWORDS = (
    "孩子",
    "女儿",
    "女孩",
    "闺女",
    "姑娘",
    "小孩",
    "小朋友",
    "宝宝",
    "女娃",
    "訾非",
)


@dataclass
class SrtTextSkillSettings:
    name_replacements: dict[str, str] = field(default_factory=dict)
    child_girl_keywords: tuple[str, ...] = DEFAULT_CHILD_GIRL_KEYWORDS
    child_pronoun_enabled: bool = True
    child_pronoun_window: int = 2


@dataclass
class SrtTextSkillStats:
    name_replacements: int = 0
    child_pronouns: int = 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="处理 divorce_audio.env PATH 下的全部音频，并在音频目录写出 *_字幕.srt。"
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_FILE), help="配置文件路径")
    parser.add_argument(
        "--common-env",
        default=str(DEFAULT_COMMON_ENV_FILE),
        help="通用环境变量文件路径",
    )
    parser.add_argument(
        "--target-env",
        default=str(DEFAULT_TARGET_ENV_FILE),
        help="目标音频环境变量文件路径，必须包含 PATH",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="保留中间音频和 pipeline 临时输出",
    )
    parser.add_argument(
        "--fix-existing-srt",
        action="store_true",
        help="不重新转写，仅对 PATH 下已有的 *_字幕.srt 应用 SRT 文字修正规则",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    setup_logger(log_level=logging.INFO, reset_log=True)
    logger = get_logger(__name__)
    args = build_parser().parse_args(argv)

    target_env = _read_env_file(Path(args.target_env))
    audio_root = _resolve_audio_root(target_env, Path(args.target_env))
    logger.info("离婚音频入口启动: audio_root=%s", audio_root)

    settings = load_settings(args.config, args.common_env)
    name_map_path = _ensure_target_voiceprint_name_map(audio_root)
    srt_text_skills_path = _ensure_target_srt_text_skills(audio_root)
    srt_text_skills = _load_srt_text_skill_settings(srt_text_skills_path, target_env)
    _apply_target_settings(
        settings,
        target_env,
        audio_root,
        name_map_path=name_map_path,
        keep_temp=args.keep_temp,
    )
    logger.info("目标声纹姓名映射文件: %s", name_map_path.resolve())
    logger.info("目标 SRT 文字修正规则文件: %s", srt_text_skills_path.resolve())

    if args.fix_existing_srt:
        return _fix_existing_target_srt_files(audio_root, srt_text_skills, logger)

    pipeline = CudaVoxPipeline(settings)
    files = _resolve_target_audio_files(
        audio_root=audio_root,
        supported_extensions=settings.app.supported_extensions,
    )
    logger.info("待处理音频数量: %s", len(files))

    failed = 0
    written = 0
    work_output_dir = audio_root / WORK_DIR_NAME / "outputs"
    for file_path in files:
        try:
            settings.app.output_dir = str(_file_work_output_dir(work_output_dir, audio_root, file_path))
            result = pipeline.process_file(file_path)
            source_srt = result.get("srt")
            if not source_srt:
                raise RuntimeError(f"pipeline 未返回 SRT 输出: {file_path}")

            target_srt = file_path.with_name(f"{file_path.stem}{SRT_SUFFIX}.srt")
            shutil.copy2(source_srt, target_srt)
            srt_skill_stats = _apply_srt_text_skills(target_srt, srt_text_skills)
            written += 1
            logger.info(
                "已写出目标 SRT: %s，文字修正: 人名=%s，孩子女孩指代=%s",
                target_srt.resolve(),
                srt_skill_stats.name_replacements,
                srt_skill_stats.child_pronouns,
            )

            if settings.app.cleanup_temp:
                _cleanup_pipeline_srt(Path(source_srt), stop_dir=work_output_dir)
        except Exception:
            failed += 1
            logger.exception("处理失败: %s", file_path)

    logger.info("离婚音频入口结束，成功=%s，失败=%s", written, failed)
    return 1 if failed else 0


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def _read_env_file(env_path: Path) -> dict[str, str]:
    if not env_path.exists():
        raise FileNotFoundError(f"找不到目标环境变量文件: {env_path}")

    values: dict[str, str] = {}
    for line_number, raw_line in enumerate(env_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            raise ValueError(f"{env_path.name} 第 {line_number} 行格式错误，必须使用 KEY=VALUE")

        key, value = line.split("=", 1)
        key = key.strip()
        value = _strip_env_quotes(value.strip())
        if not key:
            raise ValueError(f"{env_path.name} 第 {line_number} 行 KEY 不能为空")
        values[key] = value
    return values


def _strip_env_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value


def _resolve_audio_root(target_env: dict[str, str], env_path: Path) -> Path:
    raw_path = target_env.get("PATH", "").strip()
    if not raw_path:
        raise ValueError(f"{env_path.name} 必须配置 PATH=音频目录")

    audio_root = Path(raw_path).expanduser()
    if not audio_root.is_absolute():
        audio_root = (env_path.parent / audio_root).resolve()
    else:
        audio_root = audio_root.resolve()
    if not audio_root.exists() or not audio_root.is_dir():
        raise FileNotFoundError(f"divorce_audio.env PATH 指向的目录不存在: {audio_root}")
    return audio_root


def _apply_target_settings(
    settings,
    target_env: dict[str, str],
    audio_root: Path,
    name_map_path: Path,
    keep_temp: bool,
) -> None:
    work_dir = audio_root / WORK_DIR_NAME

    settings.app.input_path = str(audio_root)
    settings.app.input_files = []
    settings.app.output_dir = str(work_dir / "outputs")
    settings.app.temp_dir = str(work_dir / "tmp")
    settings.app.cleanup_temp = not keep_temp

    settings.output.write_json = False
    settings.output.write_txt = False
    settings.output.write_srt = True

    settings.campp.db_dir = str(audio_root / VOICEPRINT_DIR_NAME)
    _apply_optional_speaker_counts(settings, target_env)
    _apply_optional_speaker_names(settings, target_env, name_map_path)

    # SRT-only workflow does not use summary/structured metadata.
    settings.qwen_text.enable_summary = False
    settings.qwen_text.enable_structured_output = False


def _apply_optional_speaker_counts(settings, target_env: dict[str, str]) -> None:
    for env_key, attr_name in (
        ("NUM_SPEAKERS", "num_speakers"),
        ("MIN_SPEAKERS", "min_speakers"),
        ("MAX_SPEAKERS", "max_speakers"),
    ):
        raw_value = target_env.get(env_key, "").strip()
        if raw_value:
            setattr(settings.pyannote, attr_name, int(raw_value))


def _ensure_target_voiceprint_name_map(audio_root: Path) -> Path:
    name_map_path = audio_root / VOICEPRINT_NAME_MAP_FILE_NAME
    if not name_map_path.exists():
        name_map_path.write_text(
            "\n".join(
                [
                    "# 声纹姓名映射，格式：speaker_id=姓名",
                    "# 示例：",
                    "# speaker_0001=罗亚",
                    "# speaker_0002=李四",
                    "",
                ]
            ),
            encoding="utf-8",
        )
    return name_map_path


def _ensure_target_srt_text_skills(audio_root: Path) -> Path:
    skills_path = audio_root / SRT_TEXT_SKILLS_FILE_NAME
    if not skills_path.exists():
        skills_path.write_text(
            "\n".join(
                [
                    "# SRT 文字修正规则，只修正识别文字，不改序号和时间轴。",
                    "# 人名同音字修正，格式：识别结果:正确写法；多个规则用英文分号分隔。",
                    "SRT_NAME_REPLACEMENTS=子非:訾非;子飞:訾非",
                    "# 如果整份 SRT 涉及孩子/女孩，字幕行附近出现这些关键词时，把单字“他”改为“她”。",
                    "SRT_CHILD_GIRL_KEYWORDS=孩子;女儿;女孩;闺女;姑娘;小孩;小朋友;宝宝;女娃;訾非",
                    "SRT_CHILD_PRONOUN_ENABLED=true",
                    "# 向前/向后各看多少条字幕文字行作为上下文。",
                    "SRT_CHILD_PRONOUN_WINDOW=2",
                    "",
                ]
            ),
            encoding="utf-8",
        )
    return skills_path


def _load_srt_text_skill_settings(
    skills_path: Path,
    target_env: dict[str, str],
) -> SrtTextSkillSettings:
    skill_env = _read_env_file(skills_path) if skills_path.exists() else {}
    values = {**skill_env, **target_env}
    return SrtTextSkillSettings(
        name_replacements=_parse_srt_replacement_map(
            values.get("SRT_NAME_REPLACEMENTS", ""),
            defaults=DEFAULT_SRT_NAME_REPLACEMENTS,
        ),
        child_girl_keywords=tuple(
            _parse_srt_list(
                values.get("SRT_CHILD_GIRL_KEYWORDS", ""),
                defaults=DEFAULT_CHILD_GIRL_KEYWORDS,
            )
        ),
        child_pronoun_enabled=_parse_bool(
            values.get("SRT_CHILD_PRONOUN_ENABLED", "true")
        ),
        child_pronoun_window=max(
            0,
            int(values.get("SRT_CHILD_PRONOUN_WINDOW", "2") or "0"),
        ),
    )


def _parse_srt_replacement_map(
    raw_value: str,
    defaults: dict[str, str],
) -> dict[str, str]:
    replacements = dict(defaults)
    if not raw_value.strip():
        return replacements

    for item in re.split(r"[;\r\n]+", raw_value):
        item = item.strip()
        if not item:
            continue
        separator = ":" if ":" in item else "="
        if separator not in item:
            raise ValueError(
                "SRT_NAME_REPLACEMENTS 格式错误，必须使用 识别结果:正确写法"
            )
        source, target = item.split(separator, 1)
        source = source.strip()
        target = target.strip()
        if not source or not target:
            raise ValueError("SRT_NAME_REPLACEMENTS 中的识别结果和正确写法不能为空")
        replacements[source] = target
    return replacements


def _parse_srt_list(raw_value: str, defaults: tuple[str, ...]) -> list[str]:
    if not raw_value.strip():
        return list(defaults)
    return [
        item.strip()
        for item in re.split(r"[;,\r\n]+", raw_value)
        if item.strip()
    ]


def _parse_bool(raw_value: str) -> bool:
    return raw_value.strip().lower() not in {"0", "false", "no", "off", "否", "关"}


def _apply_optional_speaker_names(
    settings,
    target_env: dict[str, str],
    name_map_path: Path,
) -> None:
    speaker_map = _read_speaker_name_map_file(name_map_path)
    raw_map = target_env.get("VOICEPRINT_NAME_MAP", "").strip()
    if raw_map:
        for item in re.split(r"[;\r\n]+", raw_map):
            if not item.strip():
                continue
            speaker_id, speaker_name = item.split(":", 1)
            speaker_map[speaker_id.strip()] = speaker_name.strip()

    prefix = settings.campp.speaker_prefix
    for key, value in target_env.items():
        if key.startswith(prefix) and value.strip():
            speaker_map[key.strip()] = value.strip()
    if speaker_map:
        settings.campp.speaker_name_map = speaker_map


def _read_speaker_name_map_file(name_map_path: Path) -> dict[str, str]:
    speaker_map: dict[str, str] = {}
    if not name_map_path.exists():
        return speaker_map

    for line_number, raw_line in enumerate(
        name_map_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("VOICEPRINT_NAME_MAP="):
            raw_map = _strip_env_quotes(line.split("=", 1)[1].strip())
            for item in re.split(r"[;\r\n]+", raw_map):
                if not item.strip():
                    continue
                speaker_id, speaker_name = item.split(":", 1)
                speaker_map[speaker_id.strip()] = speaker_name.strip()
            continue
        if "=" not in line:
            raise ValueError(
                f"{name_map_path.name} 第 {line_number} 行格式错误，必须使用 speaker_id=姓名"
            )
        speaker_id, speaker_name = line.split("=", 1)
        speaker_id = speaker_id.strip()
        speaker_name = speaker_name.strip()
        if not speaker_id or not speaker_name:
            raise ValueError(
                f"{name_map_path.name} 第 {line_number} 行格式错误，speaker_id 和姓名不能为空"
            )
        speaker_map[speaker_id] = speaker_name
    return speaker_map


def _resolve_target_audio_files(audio_root: Path, supported_extensions: list[str]) -> list[Path]:
    files = resolve_audio_files([], audio_root, supported_extensions)
    ignored_roots = [
        audio_root / WORK_DIR_NAME,
        audio_root / VOICEPRINT_DIR_NAME,
    ]
    return [
        path
        for path in files
        if not any(_is_relative_to(path, ignored_root) for ignored_root in ignored_roots)
    ]


def _fix_existing_target_srt_files(
    audio_root: Path,
    srt_text_skills: SrtTextSkillSettings,
    logger,
) -> int:
    files = _resolve_existing_target_srt_files(audio_root)
    logger.info("待修正已有 SRT 数量: %s", len(files))
    total_name_replacements = 0
    total_child_pronouns = 0
    failed = 0

    for srt_path in files:
        try:
            stats = _apply_srt_text_skills(srt_path, srt_text_skills)
        except Exception:
            failed += 1
            logger.exception("已有 SRT 修正失败: %s", srt_path)
            continue

        total_name_replacements += stats.name_replacements
        total_child_pronouns += stats.child_pronouns
        logger.info(
            "已修正已有 SRT: %s，文字修正: 人名=%s，孩子女孩指代=%s",
            srt_path.resolve(),
            stats.name_replacements,
            stats.child_pronouns,
        )

    logger.info(
        "已有 SRT 修正结束，成功=%s，失败=%s，人名总数=%s，孩子女孩指代总数=%s",
        len(files) - failed,
        failed,
        total_name_replacements,
        total_child_pronouns,
    )
    return 1 if failed else 0


def _resolve_existing_target_srt_files(audio_root: Path) -> list[Path]:
    ignored_roots = [
        audio_root / WORK_DIR_NAME,
        audio_root / VOICEPRINT_DIR_NAME,
    ]
    return sorted(
        path
        for path in audio_root.rglob(f"*{SRT_SUFFIX}.srt")
        if path.is_file()
        and not any(_is_relative_to(path, ignored_root) for ignored_root in ignored_roots)
    )


def _file_work_output_dir(work_output_dir: Path, audio_root: Path, file_path: Path) -> Path:
    try:
        relative_parent = file_path.parent.relative_to(audio_root)
    except ValueError:
        relative_parent = Path("external")

    if str(relative_parent) in ("", "."):
        return work_output_dir / "root"

    slug = re.sub(r"[^0-9A-Za-z._-]+", "_", "_".join(relative_parent.parts)).strip("._")
    return work_output_dir / (slug or "nested")


def _apply_srt_text_skills(
    srt_path: Path,
    skills: SrtTextSkillSettings,
) -> SrtTextSkillStats:
    raw_bytes = srt_path.read_bytes()
    has_utf8_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    text = raw_bytes.decode("utf-8-sig")
    lines = text.splitlines(keepends=True)
    if not lines:
        return SrtTextSkillStats()

    skipped_line_indexes = _find_srt_non_text_line_indexes(lines)
    text_line_indexes = [
        index
        for index, line in enumerate(lines)
        if index not in skipped_line_indexes and _line_body(line).strip()
    ]
    text_line_positions = {
        line_index: position for position, line_index in enumerate(text_line_indexes)
    }

    stats = SrtTextSkillStats()
    normalized_text_lines = [
        _apply_name_replacements(_line_body(lines[index]), skills.name_replacements)[0]
        for index in text_line_indexes
    ]
    has_child_girl_context = _contains_any_keyword(
        "\n".join(normalized_text_lines),
        skills.child_girl_keywords,
    )

    updated_lines = list(lines)
    for index, line in enumerate(lines):
        if index in skipped_line_indexes:
            continue
        body = _line_body(line)
        if not body.strip():
            continue

        updated_body, replacements = _apply_name_replacements(
            body,
            skills.name_replacements,
        )
        stats.name_replacements += replacements

        if (
            skills.child_pronoun_enabled
            and has_child_girl_context
            and "他" in updated_body
            and _line_has_child_girl_context(
                text_line_positions.get(index),
                normalized_text_lines,
                skills.child_girl_keywords,
                skills.child_pronoun_window,
            )
        ):
            updated_body, child_pronouns = _replace_child_girl_pronouns(updated_body)
            stats.child_pronouns += child_pronouns

        updated_lines[index] = updated_body + _line_ending(line)

    if stats.name_replacements or stats.child_pronouns:
        updated_text = "".join(updated_lines)
        if has_utf8_bom:
            srt_path.write_bytes(b"\xef\xbb\xbf" + updated_text.encode("utf-8"))
        else:
            srt_path.write_bytes(updated_text.encode("utf-8"))
    return stats


def _find_srt_non_text_line_indexes(lines: list[str]) -> set[int]:
    skipped: set[int] = set()
    for index, line in enumerate(lines):
        stripped = _line_body(line).strip()
        if not stripped:
            continue
        if SRT_TIMECODE_LINE_PATTERN.match(stripped):
            skipped.add(index)
            continue
        if stripped.isdigit() and _next_non_empty_line_is_timecode(lines, index + 1):
            skipped.add(index)
    return skipped


def _next_non_empty_line_is_timecode(lines: list[str], start_index: int) -> bool:
    for line in lines[start_index:]:
        stripped = _line_body(line).strip()
        if not stripped:
            continue
        return SRT_TIMECODE_LINE_PATTERN.match(stripped) is not None
    return False


def _apply_name_replacements(
    text: str,
    replacements: dict[str, str],
) -> tuple[str, int]:
    count = 0
    updated = text
    for source, target in replacements.items():
        if not source or source == target:
            continue
        occurrences = updated.count(source)
        if not occurrences:
            continue
        updated = updated.replace(source, target)
        count += occurrences
    return updated, count


def _line_has_child_girl_context(
    text_line_position: int | None,
    normalized_text_lines: list[str],
    keywords: tuple[str, ...],
    window: int,
) -> bool:
    if text_line_position is None:
        return False

    start = max(0, text_line_position - window)
    end = min(len(normalized_text_lines), text_line_position + window + 1)
    context = "\n".join(normalized_text_lines[start:end])
    return _contains_any_keyword(context, keywords)


def _contains_any_keyword(text: str, keywords: tuple[str, ...]) -> bool:
    return any(keyword and keyword in text for keyword in keywords)


def _replace_child_girl_pronouns(text: str) -> tuple[str, int]:
    return CHILD_GIRL_PRONOUN_PATTERN.subn("她", text)


def _line_body(line: str) -> str:
    return SRT_LINE_ENDING_PATTERN.sub("", line)


def _line_ending(line: str) -> str:
    match = SRT_LINE_ENDING_PATTERN.search(line)
    return match.group(1) if match else ""


def _cleanup_pipeline_srt(source_srt: Path, stop_dir: Path) -> None:
    source = source_srt.resolve()
    if source.exists():
        source.unlink()
    _prune_empty_dirs(source.parent, stop_dir=stop_dir.resolve())


def _prune_empty_dirs(start_dir: Path, stop_dir: Path) -> None:
    current = start_dir.resolve()
    while _is_relative_to(current, stop_dir) and current != stop_dir:
        try:
            current.rmdir()
        except OSError:
            break
        current = current.parent


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


if __name__ == "__main__":
    raise SystemExit(main())
