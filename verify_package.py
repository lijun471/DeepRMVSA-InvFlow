"""Verify listed repository files without installing any packages."""
from pathlib import Path
import hashlib

root = Path(__file__).resolve().parent


def main():
    entries = (root / "MANIFEST_SHA256.txt").read_text(encoding="utf-8").splitlines()
    errors = []
    checked = set()
    for line in entries:
        expected, name = line.split("  ", 1)
        f = (root / name).resolve()
        if name in checked or not f.is_relative_to(root) or not f.is_file():
            errors.append(name)
            continue
        checked.add(name)
        if hashlib.sha256(f.read_bytes()).hexdigest() != expected:
            errors.append(name)
    if errors or not entries:
        raise SystemExit("Missing, duplicate or changed files: " + ", ".join(errors))
    print(f"PASS: all {len(checked)} listed files match the SHA-256 manifest.")


if __name__ == "__main__":
    main()
