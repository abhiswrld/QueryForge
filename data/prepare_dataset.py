"""Prepare database-disjoint BIRD-SQL train/val/test ChatML JSONL splits.

Introspects SQLite schemas (``CREATE TABLE`` DDL, foreign keys, and compact
sample rows), formats prompts for ``Qwen2.5-Coder-3B-Instruct``, enforces zero
database overlap across ``train`` / ``val`` / ``test``, and writes deterministic
JSONL splits alongside ``data/splits/manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from data.download_bird import DEFAULT_RAW_DIR, BirdDatasetLayout, discover_bird_layout
from training.train_qlora import load_config

SYSTEM_PROMPT = (
    "You are an expert SQLite Text-to-SQL assistant. Given the database schema, "
    "optional domain evidence, and a natural-language question, write a single valid "
    "SQLite SQL query that answers the question. Output only the SQL query with no "
    "explanation or markdown formatting."
)

_SIMPLE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_JOIN_KW_RE = re.compile(r"\bJOIN\b", re.IGNORECASE)
_COMPLEX_KW_RE = re.compile(
    r"\b(?:GROUP\s+BY|HAVING|DISTINCT|UNION|INTERSECT|EXCEPT|CASE\s+WHEN|IIF\s*\()\b",
    re.IGNORECASE,
)
_SUBQUERY_RE = re.compile(r"\(\s*SELECT\b", re.IGNORECASE)
_SQL_KEYWORDS = frozenset(
    {
        "SELECT",
        "FROM",
        "WHERE",
        "GROUP",
        "ORDER",
        "BY",
        "JOIN",
        "LEFT",
        "RIGHT",
        "INNER",
        "OUTER",
        "ON",
        "AS",
        "AND",
        "OR",
        "NOT",
        "NULL",
        "IS",
        "IN",
        "EXISTS",
        "CASE",
        "WHEN",
        "THEN",
        "ELSE",
        "END",
        "LIMIT",
        "OFFSET",
        "HAVING",
        "UNION",
        "ALL",
        "DISTINCT",
        "COUNT",
        "SUM",
        "AVG",
        "MIN",
        "MAX",
        "DATE",
        "TIME",
        "YEAR",
        "MONTH",
        "DAY",
        "KEY",
        "TABLE",
        "INDEX",
        "VALUES",
        "DEFAULT",
        "CHECK",
        "PRIMARY",
        "FOREIGN",
        "REFERENCES",
        "DESC",
        "ASC",
        "LIKE",
        "BETWEEN",
        "CAST",
    }
)


def _quote_ident(name: str, style: str = "double") -> str:
    """Quote a SQLite identifier safely using double quotes or backticks."""
    if style == "double":
        escaped = name.replace('"', '""')
        return f'"{escaped}"'
    if _SIMPLE_IDENT_RE.match(name) and name.upper() not in _SQL_KEYWORDS:
        return name
    escaped = name.replace("`", "``")
    return f"`{escaped}`"


def _format_sample_value(value: Any, max_len: int = 40) -> str:
    """Format a cell value concisely for schema sample comments."""
    if value is None:
        return "NULL"
    if isinstance(value, bytes):
        return "<BLOB>"
    if isinstance(value, str):
        compact = " ".join(value.split())
        if len(compact) > max_len:
            compact = f"{compact[: max_len - 3]}..."
        return repr(compact)
    return str(value)


def introspect_sqlite_schema(
    db_path: Path,
    sample_rows: int = 2,
    max_ddl_chars_for_samples: int = 4200,
) -> str:
    """Extract compact DDL, foreign keys, and bounded sample rows from SQLite."""
    uri = f"file:{db_path.resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]

        ddl_blocks: list[str] = []
        table_columns: dict[str, list[str]] = {}
        for table in tables:
            q_table_sqlite = _quote_ident(table, style="double")
            q_table_prompt = _quote_ident(table, style="backtick")
            cols = conn.execute(f"PRAGMA table_info({q_table_sqlite})").fetchall()
            fks = conn.execute(f"PRAGMA foreign_key_list({q_table_sqlite})").fetchall()

            col_names = [col[1] for col in cols]
            table_columns[table] = col_names

            lines: list[str] = []
            for _, col_name, col_type, notnull, _, pk in cols:
                col_type_str = (col_type or "TEXT").strip()
                parts = [f"  {_quote_ident(col_name, style='backtick')} {col_type_str}"]
                if pk:
                    parts.append("PRIMARY KEY")
                elif notnull:
                    parts.append("NOT NULL")
                lines.append(" ".join(parts))

            for _, _, ref_table, from_col, to_col, *_ in fks:
                q_from = _quote_ident(from_col, style="backtick")
                q_ref_table = _quote_ident(ref_table, style="backtick")
                q_to = _quote_ident(to_col, style="backtick") if to_col else q_from
                lines.append(f"  FOREIGN KEY ({q_from}) REFERENCES {q_ref_table}({q_to})")

            ddl_blocks.append(f"CREATE TABLE {q_table_prompt} (\n" + ",\n".join(lines) + "\n);")

        ddl_text = "\n\n".join(ddl_blocks)
        if sample_rows <= 0 or len(ddl_text) > max_ddl_chars_for_samples:
            return ddl_text

        sample_blocks: list[str] = []
        for table in tables:
            q_table_sqlite = _quote_ident(table, style="double")
            rows = conn.execute(f"SELECT * FROM {q_table_sqlite} LIMIT {sample_rows}").fetchall()
            if not rows:
                continue
            headers = ", ".join(table_columns[table])
            rendered_rows = [
                "--   (" + ", ".join(_format_sample_value(val) for val in row) + ")" for row in rows
            ]
            header_line = f"-- Sample rows for {table} ({headers}):\n"
            sample_blocks.append(header_line + "\n".join(rendered_rows))

        if not sample_blocks:
            return ddl_text
        return ddl_text + "\n\n" + "\n".join(sample_blocks)


def format_user_prompt(
    db_id: str,
    schema_text: str,
    question: str,
    evidence: str | None = None,
) -> str:
    """Build the user turn combining DDL schema, optional evidence, and question."""
    sections = [
        f"Database: {db_id}",
        f"Schema:\n```sql\n{schema_text}\n```",
    ]
    cleaned_evidence = (evidence or "").strip()
    if cleaned_evidence:
        sections.append(f"Evidence: {cleaned_evidence}")
    sections.append(f"Question: {question.strip()}")
    return "\n\n".join(sections)


def format_chat_example(record: dict[str, Any], schema_text: str) -> dict[str, Any]:
    """Convert a raw BIRD record and schema string into a ChatML JSONL entry."""
    question = str(record["question"]).strip()
    evidence = str(record.get("evidence") or "").strip()
    gold_sql = str(record["SQL"]).strip()
    db_id = str(record["db_id"]).strip()
    difficulty = str(record.get("difficulty") or "unknown").strip()

    user_content = format_user_prompt(
        db_id=db_id,
        schema_text=schema_text,
        question=question,
        evidence=evidence,
    )
    return {
        "question_id": record.get("question_id"),
        "db_id": db_id,
        "difficulty": difficulty,
        "question": question,
        "evidence": evidence,
        "sql": gold_sql,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": gold_sql},
        ],
    }


def infer_sql_complexity(sql: str) -> str:
    """Classify a SQL query by structural complexity for targeted training sampling."""
    joins = len(_JOIN_KW_RE.findall(sql))
    has_subquery = bool(_SUBQUERY_RE.search(sql))
    if joins >= 2 or (joins >= 1 and has_subquery):
        return "multi_join"
    if joins >= 1 or has_subquery or bool(_COMPLEX_KW_RE.search(sql)):
        return "join_or_agg"
    return "simple"


def sample_targeted_train_examples(
    examples: Sequence[dict[str, Any]],
    target_n: int,
    seed: int,
    complex_fraction: float = 0.0,
) -> list[dict[str, Any]]:
    """Sample training examples, optionally upweighting multi-join/aggregation queries."""
    if complex_fraction <= 0.0 or target_n <= 0 or len(examples) <= target_n:
        return stratified_sample(examples, target_n=target_n, seed=seed)

    clamped_frac = min(1.0, complex_fraction)
    complex_pool: list[dict[str, Any]] = []
    simple_pool: list[dict[str, Any]] = []
    for ex in examples:
        bucket = infer_sql_complexity(str(ex.get("sql") or ex.get("SQL") or ""))
        if bucket == "simple":
            simple_pool.append(ex)
        else:
            complex_pool.append(ex)

    want_complex = min(len(complex_pool), round(target_n * clamped_frac))
    want_simple = min(len(simple_pool), target_n - want_complex)
    selected = stratified_sample(complex_pool, target_n=want_complex, seed=seed) + (
        stratified_sample(simple_pool, target_n=want_simple, seed=seed + 1)
    )

    # Top up from whichever pool still has unused examples so exact target_n is met.
    if len(selected) < target_n:
        used_ids = {id(item) for item in selected}
        remaining = [ex for ex in examples if id(ex) not in used_ids]
        selected.extend(
            stratified_sample(remaining, target_n=target_n - len(selected), seed=seed + 2)
        )
    return selected


def stratified_sample(
    records: Sequence[dict[str, Any]],
    target_n: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministically sample ``target_n`` items preserving difficulty/db mix."""
    if target_n <= 0 or not records:
        return []
    if len(records) <= target_n:
        return list(records)

    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = (str(rec.get("difficulty") or "unknown"), str(rec["db_id"]))
        buckets[key].append(rec)

    for bucket in buckets.values():
        rng.shuffle(bucket)

    total = len(records)
    selected: list[dict[str, Any]] = []
    remainders: list[tuple[float, tuple[str, str]]] = []
    leftovers: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for key in sorted(buckets):
        bucket = buckets[key]
        exact = (len(bucket) * target_n) / total
        take = min(len(bucket), int(exact))
        selected.extend(bucket[:take])
        leftovers[key] = bucket[take:]
        remainders.append((exact - take, key))

    remainders.sort(key=lambda item: (-item[0], item[1]))
    need = target_n - len(selected)
    for _, key in remainders:
        if need <= 0:
            break
        if leftovers[key]:
            selected.append(leftovers[key].pop(0))
            need -= 1

    if need > 0:
        pool = [rec for key in sorted(leftovers) for rec in leftovers[key]]
        rng.shuffle(pool)
        selected.extend(pool[:need])

    return selected


def split_by_db_id(
    records: Sequence[dict[str, Any]],
    val_target: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition records into database-disjoint (train_pool, val_pool) lists."""
    by_db: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_db[str(rec["db_id"])].append(rec)

    db_ids = sorted(by_db)
    if len(db_ids) < 2:
        raise ValueError("Database-disjoint splitting requires at least 2 distinct databases.")

    rng = random.Random(seed)
    rng.shuffle(db_ids)

    val_dbs: set[str] = set()
    val_count = 0
    for db_id in db_ids:
        if len(val_dbs) >= len(db_ids) - 1:
            break
        if val_count < val_target or not val_dbs:
            val_dbs.add(db_id)
            val_count += len(by_db[db_id])
        if val_count >= val_target:
            break

    train_pool = [rec for rec in records if rec["db_id"] not in val_dbs]
    val_pool = [rec for rec in records if rec["db_id"] in val_dbs]
    return train_pool, val_pool


def _resolve_db_path(databases_dir: Path, db_id: str) -> Path:
    """Resolve ``<databases_dir>/<db_id>/<db_id>.sqlite`` and verify it exists."""
    candidate = databases_dir / db_id / f"{db_id}.sqlite"
    if candidate.exists():
        return candidate
    matches = list(databases_dir.rglob(f"{db_id}.sqlite"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"SQLite file for db_id='{db_id}' not found under {databases_dir}")


def _build_examples(
    records: Sequence[dict[str, Any]],
    databases_dir: Path,
    sample_rows: int,
    max_ddl_chars_for_samples: int,
    schema_cache: dict[str, str],
) -> list[dict[str, Any]]:
    """Convert raw BIRD items into ChatML examples using cached schema strings."""
    examples: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        db_id = str(rec["db_id"])
        if db_id not in schema_cache:
            db_path = _resolve_db_path(databases_dir, db_id)
            schema_cache[db_id] = introspect_sqlite_schema(
                db_path,
                sample_rows=sample_rows,
                max_ddl_chars_for_samples=max_ddl_chars_for_samples,
            )

        normalized = dict(rec)
        if normalized.get("question_id") is None:
            normalized["question_id"] = idx
        examples.append(format_chat_example(normalized, schema_cache[db_id]))
    return examples


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Write ChatML examples to UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _split_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute compact metadata summary for a prepared split."""
    char_lengths = [sum(len(m["content"]) for m in row["messages"]) for row in rows]
    max_chars = max(char_lengths, default=0)
    mean_chars = round(sum(char_lengths) / len(char_lengths), 1) if char_lengths else 0.0
    complexity_mix = dict(
        sorted(Counter(infer_sql_complexity(str(row.get("sql") or "")) for row in rows).items())
    )
    return {
        "count": len(rows),
        "db_ids": sorted({str(row["db_id"]) for row in rows}),
        "difficulties": dict(sorted(Counter(row["difficulty"] for row in rows).items())),
        "complexity_mix": complexity_mix,
        "mean_chars": mean_chars,
        "max_chars": max_chars,
        "est_max_tokens": round(max_chars / 3.5),
    }


def _filter_by_char_budget(
    examples: Sequence[dict[str, Any]],
    max_total_chars: int | None,
) -> tuple[list[dict[str, Any]], int]:
    """Drop examples exceeding ``max_total_chars`` so training stays in context."""
    if max_total_chars is None or max_total_chars <= 0:
        return list(examples), 0
    kept = [
        ex for ex in examples if sum(len(m["content"]) for m in ex["messages"]) <= max_total_chars
    ]
    return kept, len(examples) - len(kept)


def prepare_splits(
    layout: BirdDatasetLayout,
    output_dir: Path = Path("data/splits"),
    max_train_samples: int = 3000,
    val_samples: int = 300,
    test_samples: int = 300,
    seed: int = 42,
    sample_rows: int = 2,
    max_ddl_chars_for_samples: int = 4200,
    max_train_chars: int | None = 7200,
    complex_fraction: float = 0.0,
) -> dict[str, Any]:
    """Build database-disjoint ChatML JSONL splits and write ``manifest.json``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    schema_cache: dict[str, str] = {}
    manifest: dict[str, Any] = {
        "seed": seed,
        "sample_rows": sample_rows,
        "max_ddl_chars_for_samples": max_ddl_chars_for_samples,
        "max_train_chars": max_train_chars,
        "complex_fraction": complex_fraction,
        "splits": {},
        "dropped_over_budget": {},
        "test_question_ids": [],
        "db_disjoint": True,
    }

    test_dbs: set[str] = set()
    if layout.dev_json and layout.dev_databases_dir:
        dev_records = json.loads(layout.dev_json.read_text(encoding="utf-8"))
        test_raw = stratified_sample(dev_records, target_n=test_samples, seed=seed)
        test_examples = _build_examples(
            test_raw,
            layout.dev_databases_dir,
            sample_rows=sample_rows,
            max_ddl_chars_for_samples=max_ddl_chars_for_samples,
            schema_cache=schema_cache,
        )
        _write_jsonl(output_dir / "test.jsonl", test_examples)
        manifest["splits"]["test"] = _split_summary(test_examples)
        manifest["test_question_ids"] = [ex["question_id"] for ex in test_examples]
        test_dbs = set(manifest["splits"]["test"]["db_ids"])
    else:
        print("Warning: dev.json/dev_databases not found; skipping test.jsonl.", file=sys.stderr)

    if layout.train_json and layout.train_databases_dir:
        train_records = json.loads(layout.train_json.read_text(encoding="utf-8"))
        # Guarantee zero DB overlap even if custom BIRD archives share db_ids.
        filtered_train = [r for r in train_records if r["db_id"] not in test_dbs]
        train_pool, val_pool = split_by_db_id(filtered_train, val_target=val_samples, seed=seed)

        train_all = _build_examples(
            train_pool,
            layout.train_databases_dir,
            sample_rows=sample_rows,
            max_ddl_chars_for_samples=max_ddl_chars_for_samples,
            schema_cache=schema_cache,
        )
        train_fit, dropped_train = _filter_by_char_budget(train_all, max_train_chars)
        train_examples = sample_targeted_train_examples(
            train_fit,
            target_n=max_train_samples,
            seed=seed,
            complex_fraction=complex_fraction,
        )

        val_all = _build_examples(
            val_pool,
            layout.train_databases_dir,
            sample_rows=sample_rows,
            max_ddl_chars_for_samples=max_ddl_chars_for_samples,
            schema_cache=schema_cache,
        )
        val_fit, dropped_val = _filter_by_char_budget(val_all, max_train_chars)
        val_examples = stratified_sample(val_fit, target_n=val_samples, seed=seed)

        _write_jsonl(output_dir / "train.jsonl", train_examples)
        _write_jsonl(output_dir / "val.jsonl", val_examples)
        manifest["splits"]["train"] = _split_summary(train_examples)
        manifest["splits"]["val"] = _split_summary(val_examples)
        manifest["dropped_over_budget"] = {"train": dropped_train, "val": dropped_val}

        train_dbs = set(manifest["splits"]["train"]["db_ids"])
        val_dbs = set(manifest["splits"]["val"]["db_ids"])
        manifest["db_disjoint"] = (
            train_dbs.isdisjoint(val_dbs)
            and train_dbs.isdisjoint(test_dbs)
            and val_dbs.isdisjoint(test_dbs)
        )
        if not manifest["db_disjoint"]:
            raise RuntimeError("Database leakage detected across train/val/test splits.")
    else:
        print(
            "Note: train.json/train_databases not found; skipped train.jsonl and val.jsonl.",
            file=sys.stderr,
        )

    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for BIRD-SQL dataset preparation."""
    cfg = load_config()
    parser = argparse.ArgumentParser(
        description="Prepare database-disjoint BIRD-SQL ChatML splits."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--max-train-samples", type=int, default=cfg.data.max_train_samples)
    parser.add_argument("--val-samples", type=int, default=cfg.data.val_samples)
    parser.add_argument("--test-samples", type=int, default=cfg.data.test_samples)
    parser.add_argument("--seed", type=int, default=cfg.data.seed)
    parser.add_argument("--sample-rows", type=int, default=2)
    parser.add_argument("--max-ddl-chars-for-samples", type=int, default=4200)
    parser.add_argument(
        "--max-train-chars",
        type=int,
        default=int(cfg.model.max_seq_length * 3.5),
    )
    parser.add_argument(
        "--complex-fraction",
        type=float,
        default=0.0,
        help="Target fraction of multi-join/aggregation examples in train.jsonl (0=uniform).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Entrypoint for BIRD-SQL dataset preparation."""
    args = parse_args(argv)
    layout = discover_bird_layout(args.raw_dir)
    manifest = prepare_splits(
        layout=layout,
        output_dir=args.output_dir,
        max_train_samples=args.max_train_samples,
        val_samples=args.val_samples,
        test_samples=args.test_samples,
        seed=args.seed,
        sample_rows=args.sample_rows,
        max_ddl_chars_for_samples=args.max_ddl_chars_for_samples,
        max_train_chars=args.max_train_chars,
        complex_fraction=args.complex_fraction,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
