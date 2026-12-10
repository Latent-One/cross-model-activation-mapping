"""Fetch the frozen LRE fact files from their publisher and verify their recorded hashes."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
REVISION = "1b9ec3cf2b8368e42bde7e80fcef384312a6ec07"
MANIFEST = HERE / "lre_residual_map.jsonl"
DESTINATION = HERE / f"lre-factual-{REVISION}"
BASE_URL = "https://lre.baulab.info/data/factual/"


def main():
    record = json.loads(MANIFEST.read_text(encoding="utf-8").splitlines()[0])
    expected = record["file_hashes"]
    DESTINATION.mkdir(exist_ok=True)
    for name, digest in sorted(expected.items()):
        target = DESTINATION / name
        if target.exists():
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            if actual == digest:
                continue
            raise ValueError(f"Existing file has the wrong hash: {target}")
        with urlopen(BASE_URL + name, timeout=30) as response:
            payload = response.read()
        actual = hashlib.sha256(payload).hexdigest()
        if actual != digest:
            raise ValueError(f"Publisher file changed: {name}: expected {digest}, got {actual}")
        temporary = target.with_suffix(target.suffix + ".partial")
        temporary.write_bytes(payload)
        temporary.replace(target)
        print(f"verified {name}")
    print(f"Frozen LRE data ready at {DESTINATION}")


if __name__ == "__main__":
    main()
