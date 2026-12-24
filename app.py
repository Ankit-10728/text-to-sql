"""Demo: ask a question in English, see the SQL and its results."""
import sqlite3, tempfile, time
from pathlib import Path
import pandas as pd
import streamlit as st
from baseline import connect, get_schema, extract_sql

DATA = Path("spider_data/database")
MAX_ROWS = 200
ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}


def safe_run(db, sql, timeout=10):
    """Run one query that can only read. Returns (table, error)."""
    conn = connect(db)  # opened read-only
    # also refuse everything except reading, including ATTACH and PRAGMA
    conn.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in ALLOWED else sqlite3.SQLITE_DENY)
    start = time.time()
    conn.set_progress_handler(lambda: time.time() - start > timeout, 10000)
    try:
        cur = conn.execute(sql)
        columns = [c[0] for c in cur.description or []]
        return pd.DataFrame(cur.fetchmany(MAX_ROWS), columns=columns), None
    except Exception as e:
        return None, str(e)
    finally:
        conn.close()


def answer(generate, db, question, retries=2):
    schema = get_schema(db)
    sql = extract_sql(generate(schema, question))
    table, error = safe_run(db, sql)
    attempts = [(sql, error)]
    while error and len(attempts) <= retries:
        feedback = (f"{question}\n\nThis query failed:\n{sql}\nError: {error}\n"
                    "Write a corrected query using only tables and columns in the schema.")
        sql = extract_sql(generate(schema, feedback))
        table, error = safe_run(db, sql)
        attempts.append((sql, error))
    return table, attempts


@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    from finetuned import load_finetuned
    return load_finetuned("adapter")


def main():
    st.title("Text-to-SQL")
    st.caption("Fine-tuned Qwen2.5-Coder-1.5B. It can make mistakes, so check the SQL.")

    upload = st.file_uploader("Upload a SQLite database (optional)", type=["sqlite", "db"])
    if upload:
        tmp = Path(tempfile.gettempdir()) / f"upload_{upload.file_id}.sqlite"
        tmp.write_bytes(upload.getvalue())
        db = tmp
    else:
        names = sorted(p.name for p in DATA.iterdir() if (p / f"{p.name}.sqlite").exists())
        name = st.selectbox("Or pick a sample database", names)
        db = DATA / name / f"{name}.sqlite"

    try:
        schema = get_schema(db)
    except sqlite3.DatabaseError:
        st.error("This file is not a readable SQLite database.")
        return
    with st.expander("Tables and columns"):
        st.code(schema, language="sql")

    question = st.text_input("Your question")
    if st.button("Run") and question.strip():
        generate = load_model()
        with st.spinner("Writing SQL..."):
            table, attempts = answer(generate, db, question)
        sql, error = attempts[-1]
        st.code(sql, language="sql")
        if len(attempts) > 1:
            st.info(f"The first query failed, so the model retried {len(attempts) - 1} time(s).")
        if error:
            st.error(f"Could not run this query: {error}")
        else:
            st.dataframe(table)


if __name__ == "__main__":
    main()