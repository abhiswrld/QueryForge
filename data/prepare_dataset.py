"""Prepare database-disjoint BIRD-SQL train/val/test ChatML JSONL splits.

Implemented in Phase 1A: extracts DDL schemas, foreign keys, and sample rows,
formats prompts for Qwen2.5-Coder-3B-Instruct, and guarantees zero DB overlap
between training/validation and the locked 300-query test set.
"""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dataset preparation."""
    parser = argparse.ArgumentParser(description="Prepare BIRD-SQL ChatML splits.")
    parser.add_argument("--raw-dir", default="data/raw/bird", help="Path to extracted BIRD data.")
    parser.add_argument("--output-dir", default="data/splits", help="Output split directory.")
    return parser.parse_args()


def main() -> None:
    """Entrypoint for BIRD-SQL dataset preparation."""
    _ = parse_args()
    raise NotImplementedError("Dataset preparation will be implemented in Phase 1A.")


if __name__ == "__main__":
    main()
