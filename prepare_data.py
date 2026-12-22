"""Turn Spider's training set into chat examples for fine-tuning."""
import json, random
from pathlib import Path
from baseline import get_schema

DATA = Path("spider_data")
# must match the system message used in baseline.py
SYSTEM = "You write SQLite queries. Reply with one SQL query only."


def to_example(ex):
    db = DATA / "database" / ex["db_id"] / f"{ex['db_id']}.sqlite"
    user = f"Schema:\n{get_schema(db)}\n\nQuestion: {ex['question']}"
    return {
        "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        "completion": [{"role": "assistant", "content": ex["query"]}],
    }


def main():
    rows = json.loads((DATA / "train_spider.json").read_text(encoding="utf-8"))
    # hold out whole databases, to tune settings without touching dev.json
    dbs = sorted({r["db_id"] for r in rows})
    random.seed(42)
    val_dbs = set(random.sample(dbs, max(1, len(dbs) // 20)))
    splits = {"train.jsonl": [r for r in rows if r["db_id"] not in val_dbs],
              "val.jsonl": [r for r in rows if r["db_id"] in val_dbs]}
    for name, items in splits.items():
        with open(name, "w", encoding="utf-8") as f:
            for r in items:
                f.write(json.dumps(to_example(r)) + "\n")
        print(f"{name}: {len(items)} examples")


if __name__ == "__main__":
    main()