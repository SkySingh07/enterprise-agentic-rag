"""Offline CLI to build and persist the local BM25 lexical index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config.settings import get_settings  # noqa: E402
from src.retrieval.lexical import build_lexical_index_from_local_corpus  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build local BM25 lexical index from verified local corpus."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path (defaults to Settings.lexical_index_path).",
    )
    args = parser.parse_args()

    settings = get_settings()
    target = args.output or Path(settings.lexical_index_path)
    index = build_lexical_index_from_local_corpus(settings)
    saved = index.save_json(target, base_dir=Path.cwd())
    print(
        f"Saved lexical index: path={saved} chunks={index.chunk_count} "
        f"index_fingerprint={index.index_fingerprint[:12]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
