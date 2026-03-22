from __future__ import annotations

import hashlib
import os
import re
from datetime import date
from pathlib import Path
from typing import Optional

from dateutil import parser as date_parser


def stable_id(text: str, *, prefix: str) -> str:
    h = hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()  # short + stable
    return f"{prefix}_{h[:16]}"


def read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def clean_whitespace(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def guess_title_from_filename(path: Path) -> str:
    stem = path.stem
    stem = re.sub(r"[_\-]+", " ", stem).strip()
    return stem or path.name


def parse_date_maybe(value: object) -> Optional[date]:
    if value is None:
        return None
    if isinstance(value, date):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return date_parser.parse(value).date()
        except Exception:
            return None
    return None


def normalize_path(path: Path) -> str:
    try:
        return str(path.resolve())
    except Exception:
        return os.path.abspath(str(path))

