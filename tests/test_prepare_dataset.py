"""Unit tests for BIRD-SQL schema introspection and database-disjoint splitting."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from data.download_bird import BirdDatasetLayout
from data.prepare_dataset import (
    infer_sql_complexity,
    introspect_sqlite_schema,
    prepare_splits,
    sample_targeted_train_examples,
    split_by_db_id,
    stratified_sample,
)


def _create_sample_db(db_path: Path, with_rows: bool = True) -> None:
    """Create a small SQLite database with spaces in names and a foreign key."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE schools (CDSCode TEXT PRIMARY KEY, County TEXT NOT NULL)")
        conn.execute(
            """
            CREATE TABLE frpm (
                CDSCode TEXT PRIMARY KEY,
                `Free Meal Count (K-12)` INTEGER,
                FOREIGN KEY (CDSCode) REFERENCES schools(CDSCode)
            )
            """
        )
        if with_rows:
            conn.execute("INSERT INTO schools VALUES ('001', 'Alameda')")
            conn.execute("INSERT INTO frpm VALUES ('001', 120)")
        conn.commit()


def test_introspect_sqlite_schema_includes_fk_quotes_and_samples(tmp_path: Path) -> None:
    """Schema formatter quotes special identifiers and renders FKs and sample rows."""
    db_path = tmp_path / "california_schools.sqlite"
    _create_sample_db(db_path, with_rows=True)

    schema = introspect_sqlite_schema(db_path, sample_rows=2)

    assert "CREATE TABLE schools" in schema
    assert "`Free Meal Count (K-12)` INTEGER" in schema
    assert "FOREIGN KEY (CDSCode) REFERENCES schools(CDSCode)" in schema
    assert "-- Sample rows for frpm" in schema
    assert "'001', 120" in schema


def test_introspect_skips_samples_when_ddl_exceeds_budget(tmp_path: Path) -> None:
    """Large schemas suppress sample rows so prompts remain within context budget."""
    db_path = tmp_path / "wide.sqlite"
    _create_sample_db(db_path, with_rows=True)

    schema = introspect_sqlite_schema(db_path, sample_rows=2, max_ddl_chars_for_samples=10)
    assert "CREATE TABLE" in schema
    assert "-- Sample rows" not in schema


def test_split_by_db_id_guarantees_disjoint_databases() -> None:
    """Train and validation pools must share zero databases."""
    records = [
        {"question_id": i, "db_id": f"db_{i % 4}", "difficulty": "simple"} for i in range(40)
    ]
    train_pool, val_pool = split_by_db_id(records, val_target=10, seed=42)

    train_dbs = {r["db_id"] for r in train_pool}
    val_dbs = {r["db_id"] for r in val_pool}
    assert train_dbs
    assert val_dbs
    assert train_dbs.isdisjoint(val_dbs)
    assert len(train_pool) + len(val_pool) == len(records)


def test_stratified_sample_is_deterministic_and_exact_count() -> None:
    """Stratified sampler returns deterministic counts matching requested target."""
    records = [
        {"question_id": i, "db_id": f"db_{i % 3}", "difficulty": "simple" if i < 60 else "moderate"}
        for i in range(90)
    ]
    sample_a = stratified_sample(records, target_n=15, seed=42)
    sample_b = stratified_sample(records, target_n=15, seed=42)

    assert len(sample_a) == 15
    assert [r["question_id"] for r in sample_a] == [r["question_id"] for r in sample_b]


def test_prepare_splits_end_to_end_enforces_zero_leakage(tmp_path: Path) -> None:
    """Full split generation creates ChatML JSONL files with disjoint train/val/test DBs."""
    train_db_dir = tmp_path / "train_databases"
    dev_db_dir = tmp_path / "dev_databases"
    for db_name in ("db_a", "db_b", "db_c"):
        _create_sample_db(train_db_dir / db_name / f"{db_name}.sqlite")
    _create_sample_db(dev_db_dir / "db_dev" / "db_dev.sqlite")

    # Include an overlapping db_id in train_json to verify explicit exclusion against test_dbs.
    train_rows = [
        {
            "question_id": idx,
            "db_id": ["db_a", "db_b", "db_c", "db_dev"][idx % 4],
            "question": f"Count schools {idx}?",
            "evidence": "County = 'Alameda'",
            "SQL": "SELECT COUNT(*) FROM schools",
            "difficulty": "simple" if idx % 2 == 0 else "moderate",
        }
        for idx in range(24)
    ]
    dev_rows = [
        {
            "question_id": 100 + idx,
            "db_id": "db_dev",
            "question": f"Dev question {idx}?",
            "evidence": "",
            "SQL": "SELECT CDSCode FROM schools",
            "difficulty": "challenging" if idx == 0 else "simple",
        }
        for idx in range(6)
    ]

    train_json = tmp_path / "train.json"
    dev_json = tmp_path / "dev.json"
    train_json.write_text(json.dumps(train_rows), encoding="utf-8")
    dev_json.write_text(json.dumps(dev_rows), encoding="utf-8")

    layout = BirdDatasetLayout(
        root_dir=tmp_path,
        dev_json=dev_json,
        dev_databases_dir=dev_db_dir,
        train_json=train_json,
        train_databases_dir=train_db_dir,
        sqlite_count=4,
    )
    out_dir = tmp_path / "splits"
    manifest = prepare_splits(
        layout=layout,
        output_dir=out_dir,
        max_train_samples=10,
        val_samples=5,
        test_samples=4,
        seed=42,
    )

    assert manifest["db_disjoint"] is True
    assert manifest["splits"]["test"]["count"] == 4
    assert manifest["splits"]["test"]["db_ids"] == ["db_dev"]
    assert "db_dev" not in manifest["splits"]["train"]["db_ids"]
    assert "db_dev" not in manifest["splits"]["val"]["db_ids"]

    first_test = json.loads((out_dir / "test.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert [m["role"] for m in first_test["messages"]] == ["system", "user", "assistant"]
    assert "CREATE TABLE schools" in first_test["messages"][1]["content"]


def test_infer_sql_complexity_and_targeted_sampling() -> None:
    """Targeted v2 sampler upweights multi-join and aggregation/distinct queries."""
    assert infer_sql_complexity("SELECT id FROM schools WHERE county = 'Alameda'") == "simple"
    assert infer_sql_complexity("SELECT DISTINCT county FROM schools") == "join_or_agg"
    assert (
        infer_sql_complexity(
            "SELECT s.id FROM schools s JOIN frpm f ON s.id = f.id JOIN sat t ON s.id = t.id"
        )
        == "multi_join"
    )

    pool = [
        {"question_id": i, "db_id": f"db_{i % 3}", "difficulty": "unknown", "sql": "SELECT 1"}
        for i in range(40)
    ] + [
        {
            "question_id": 100 + i,
            "db_id": f"db_{i % 3}",
            "difficulty": "unknown",
            "sql": "SELECT DISTINCT a.id FROM a JOIN b ON a.id = b.id",
        }
        for i in range(40)
    ]
    targeted = sample_targeted_train_examples(pool, target_n=20, seed=42, complex_fraction=0.7)
    assert len(targeted) == 20
    complex_count = sum(1 for r in targeted if infer_sql_complexity(r["sql"]) != "simple")
    assert complex_count == 14
