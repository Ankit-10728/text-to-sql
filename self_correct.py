"""Retry crashed queries by showing the model its error message."""
import json
from pathlib import Path
from baseline import get_schema, run_sql, same_result, extract_sql

DATA = Path("spider_data")
MAX_RETRIES = 2


def repair(generate, db, question, sql, error):
    """Retry until the query runs. Uses only the error message, never the correct answer."""
    schema = get_schema(db)
    result = None
    for _ in range(MAX_RETRIES):
        feedback = (f"{question}\n\nThis query failed:\n{sql}\nError: {error}\n"
                    "Write a corrected query using only tables and columns in the schema.")
        sql = extract_sql(generate(schema, feedback))
        result, error = run_sql(db, sql)
        if error is None:
            break
    return sql, result, error


def main(generate, in_file="results_finetuned.jsonl", out_file="results_selfcorrect.jsonl"):
    rows = [json.loads(line) for line in open(in_file, encoding="utf-8")]
    failed = [r for r in rows if r["error"]]
    print(f"Retrying {len(failed)} crashed queries")
    for i, r in enumerate(failed, 1):
        db = DATA / "database" / r["db_id"] / f"{r['db_id']}.sqlite"
        r["first_pred"], r["first_error"] = r["pred"], r["error"]
        r["pred"], result, r["error"] = repair(generate, db, r["question"], r["pred"], r["error"])
        gold, _ = run_sql(db, r["gold"])
        r["correct"] = same_result(result, gold, r["gold"])
        if i % 10 == 0:
            print(f"{i}/{len(failed)}")
    with open(out_file, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    correct = sum(r["correct"] for r in rows)
    print(f"Now running: {sum(not r['error'] for r in failed)} of {len(failed)}")
    print(f"Now correct: {sum(r['correct'] for r in failed)} of {len(failed)}")
    print(f"Execution accuracy: {correct}/{len(rows)} = {correct / len(rows):.2%}")
    print(f"Queries that crashed: {sum(bool(r['error']) for r in rows)}")


if __name__ == "__main__":
    from finetuned import load_finetuned
    main(load_finetuned("adapter"))