"""Apply explicit document edits while preserving recognition evidence."""


SPECIAL_SPEAKERS = {"overlap": "多人重叠", "unassigned": "说话人待定"}


def paragraph_indices(payload, segment):
    label = segment.get("speaker_label") or segment.get("local_speaker", "")
    return [index for index, raw in enumerate(payload.get("raw_segments", []))
            if (raw.get("speaker_label") or raw.get("local_speaker", "")) == label
            and float(raw.get("start", 0)) >= float(segment.get("start", 0)) - 0.001
            and float(raw.get("end", 0)) <= float(segment.get("end", 0)) + 0.001]


def apply_paragraph_edits(payload, edits, assignments):
    if not isinstance(edits, dict):
        raise ValueError("文档修改格式错误。")
    segments = payload.get("segments", [])
    for key, edit in edits.items():
        if not str(key).isdigit() or int(key) >= len(segments) or not isinstance(edit, dict):
            raise ValueError("修改的文档段落无效。")
        if not isinstance(edit.get("text"), str) or edit.get("speech_mode") not in ("single", "overlap", "skip"):
            raise ValueError("正文或多人标记格式错误。")
    changed_text = False
    for key, edit in edits.items():
        segment = segments[int(key)]
        if edit["text"] != segment.get("text", ""):
            segment.setdefault("original_text", segment.get("text", ""))
            segment["text"] = edit["text"]
            segment["text_reviewed"] = True
            changed_text = True
        mode = edit["speech_mode"]
        segment["speech_mode"] = mode
        for index in paragraph_indices(payload, segment):
            raw = payload["raw_segments"][index]
            raw["speech_mode"] = mode
            if mode != "single":
                assignments[str(index)] = "overlap" if mode == "overlap" else "unassigned"
            elif assignments.get(str(index)) in SPECIAL_SPEAKERS:
                assignments[str(index)] = raw.get("speaker_label") or raw.get("local_speaker", "")
    if changed_text and (payload.get("metadata", {}).get("structured") or payload.get("metadata", {}).get("summary")):
        payload["metadata"]["text_postprocessing_needs_refresh"] = True
