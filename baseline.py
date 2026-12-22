"""Zero-shot baseline for text-to-SQL on the Spider dev set."""
import argparse, json, re, sqlite3, time
from collections import Counter
from pathlib import Path

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def connect(db_path):
    # read-only, so generated SQL can never modify data
    conn = sqlite3.connect(f"file:{Path(db_path).resolve().as_posix()}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode(errors="ignore")
    return conn


def get_schema(db_path):
    conn = connect(db_path)
    rows = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL")
    schema = "\n".join(r[0] for r in rows)
    conn.close()
    return schema


def run_sql(db_path, sql, timeout=10):
    conn = connect(db_path)
    start = time.time()
    conn.set_progress_handler(lambda: time.time() - start > timeout, 10000)
    try:
        return conn.execute(sql).fetchall(), None
    except Exception as e:
        return None, str(e)
    finally:
        conn.close()


def same_result(pred, gold, gold_sql):
    if pred is None or gold is None:
        return False
    if "order by" in gold_sql.lower():
        return pred == gold
    return Counter(pred) == Counter(gold)


def extract_sql(text):
    block = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    sql = block.group(1) if block else text
    return sql.strip().split(";")[0].strip()


def load_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda")
    model.eval()

    def generate(schema, question):
        messages = [
            {"role": "system", "content": "You write SQLite queries. Reply with one SQL query only."},
            {"role": "user", "content": f"Schema:\n{schema}\n\nQuestion: {question}"},
        ]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        return tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

    return generate


def evaluate(data_dir, generate, limit=None, out_file="predictions.jsonl"):
    data_dir = Path(data_dir)
    examples = json.loads((data_dir / "dev.json").read_text(encoding="utf-8"))[:limit]
    correct = crashed = 0
    with open(out_file, "w", encoding="utf-8") as f:
        for i, ex in enumerate(examples, 1):
            db = data_dir / "database" / ex["db_id"] / f"{ex['db_id']}.sqlite"
            sql = extract_sql(generate(get_schema(db), ex["question"]))
            pred, error = run_sql(db, sql)
            gold, _ = run_sql(db, ex["query"])
            ok = same_result(pred, gold, ex["query"])
            correct += ok
            crashed += error is not None
            f.write(json.dumps({"db_id": ex["db_id"], "question": ex["question"], "gold": ex["query"],
                                "pred": sql, "correct": ok, "error": error}) + "\n")
            if i % 25 == 0:
                print(f"{i}/{len(examples)}  accuracy so far: {correct / i:.1%}")
    print(f"Execution accuracy: {correct}/{len(examples)} = {correct / len(examples):.2%}")
    print(f"Queries that crashed: {crashed}")
    return correct, crashed


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="spider_data")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    evaluate(a.data, load_model(), a.limit)