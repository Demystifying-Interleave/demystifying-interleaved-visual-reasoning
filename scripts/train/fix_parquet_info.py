"""Rewrite parquet_info.json keys to absolute paths (prep runs before 2026-11-25 wrote them relative to cwd).
    python scripts/train/fix_parquet_info.py <variant_root>   e.g. $LUMM_DATA/thinkmorph_train_full"""
import json
import sys
from pathlib import Path

for info in Path(sys.argv[1]).glob("*/*/parquet_info.json"):
    d = json.loads(info.read_text())
    new = {str((info.parent / Path(k).name).resolve()): v for k, v in d.items()}
    assert all(Path(k).exists() for k in new), info
    info.write_text(json.dumps(new, indent=1))
    print(info, len(new))
