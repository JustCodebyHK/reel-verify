"""Validate that every Dockerfile COPY source exists in Render's build context.

Render builds this project with the repository root as its Docker context. This
check catches the class of error reported as ``"/scripts": not found`` before a
remote build starts.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = REPO_ROOT / "backend" / "Dockerfile"


def copy_sources() -> list[tuple[int, str]]:
    sources: list[tuple[int, str]] = []
    for line_number, raw_line in enumerate(
        DOCKERFILE.read_text(encoding="utf-8").splitlines(), start=1
    ):
        match = re.match(r"^\s*COPY\s+(.+)$", raw_line, re.IGNORECASE)
        if not match:
            continue
        arguments = [
            argument for argument in match.group(1).split() if not argument.startswith("--")
        ]
        for source in arguments[:-1]:
            sources.append((line_number, source))
    return sources


def main() -> int:
    if not DOCKERFILE.is_file():
        print(f"FAIL: Dockerfile not found: {DOCKERFILE}", file=sys.stderr)
        return 1

    missing: list[tuple[int, str]] = []
    for line_number, source in copy_sources():
        source_path = (REPO_ROOT / source.rstrip("/")).resolve()
        try:
            source_path.relative_to(REPO_ROOT)
        except ValueError:
            print(
                f"FAIL Dockerfile:{line_number}: COPY source escapes the build context: {source}",
                file=sys.stderr,
            )
            return 1
        if not source_path.exists():
            missing.append((line_number, source))

    if missing:
        for line_number, source in missing:
            print(
                f"FAIL Dockerfile:{line_number}: COPY source not found in repository-root "
                f"context: /{source.rstrip('/')}",
                file=sys.stderr,
            )
        return 1

    print("PASS: every Dockerfile COPY source exists in the repository-root Docker context")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
