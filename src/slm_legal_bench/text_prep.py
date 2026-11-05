from __future__ import annotations

import re
from typing import List

_TOKEN_RE = re.compile(r"[a-z0-9]+")

def preprocess_text(text: str) -> List[str]:
    text = text.lower()
    return _TOKEN_RE.findall(text)