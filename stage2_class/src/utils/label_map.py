from __future__ import annotations

import json
from pathlib import Path
from typing import Dict


def save_label_map(label_map: Dict[str, int], out_path: str) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(label_map, indent=2))
