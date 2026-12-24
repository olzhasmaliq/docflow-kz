from __future__ import annotations

from pathlib import Path

REVIEWER_UI_HTML = Path(__file__).with_name("console.html").read_text(encoding="utf-8")
