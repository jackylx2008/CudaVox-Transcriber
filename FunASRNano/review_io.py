"""Prepare reviewed JSON/TXT/SRT before replacing any existing output."""

from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep


def replace_with_retry(source: Path, target: Path) -> None:
    """Allow short Windows sharing locks to clear, with a bounded wait."""
    delays = (0.03, 0.06, 0.12, 0.24, 0.4)
    for attempt in range(len(delays) + 1):
        try:
            source.replace(target)
            return
        except PermissionError:
            if attempt == len(delays):
                raise
            sleep(delays[attempt])


def write_text_if_changed(path: Path, text: str) -> bool:
    """Use a unique, closed temporary file and avoid replacing unchanged content."""
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        replace_with_retry(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return True


def publish_review(outputs: dict[Path, str]) -> None:
    originals = {path: path.read_bytes() if path.exists() else None for path in outputs}
    staged = {}
    replaced = []
    try:
        for path, content in outputs.items():
            with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
                staged[path] = Path(stream.name)
                stream.write(content)
        for path, temporary in staged.items():
            replace_with_retry(temporary, path)
            replaced.append(path)
    except Exception:
        for path in replaced:
            if originals[path] is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(originals[path])
        raise
    finally:
        for temporary in staged.values():
            temporary.unlink(missing_ok=True)
