# Text-to-SQL with a fine-tuned small language model

Ask a question in English and get a SQL query and its results. The model is
[Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct),
fine-tuned with QLoRA on the [Spider](https://yale-lily.github.io/spider) dataset.

## Results

Spider dev set, 1,034 questions:

| Version | Execution accuracy | Queries that crashed |
|---|---|---|
| Base model (zero-shot) | 60.44% (625) | 213 |
| Fine-tuned | 68.67% (710) | 100 |
| Fine-tuned + self-correction | **70.12% (725)** | 67 |

A query counts as correct if it returns the same rows as the reference query
(row order matters only when the reference uses `ORDER BY`). This is my own
scorer, not the official Spider evaluator, so do not compare these numbers
directly with the Spider leaderboard.

## How it works

1. The database schema and the question are sent to the model.
2. The model writes one SQLite query.
3. If the query fails, the error message is sent back for up to 2 retries.

## Training

- 6,474 training examples (very long schemas removed), 2 epochs
- 4-bit QLoRA: rank 16, alpha 32, learning rate 2e-4
- Batch size 4 with 4 gradient accumulation steps
- Google Colab, T4 GPU

## What I found

- In the base model, 199 of 213 crashes were `no such column` errors.
- Fine-tuning fixed 150 questions and broke 65.
- Self-correction made 33 of 100 crashed queries run, but only 15 of them were correct.
- Validation loss rose from 0.289 (step 600) to 0.313 (step 810) while training loss
  fell, a sign of mild overfitting.

## Limitations

- About 30% of dev questions are still answered wrongly, often without any error.
- Tested only on SQLite and English questions.

## Run it

Needs an NVIDIA GPU (tested on an RTX 3050 with 4 GB).

```bash
python -m venv venv
source venv/Scripts/activate      # Git Bash on Windows
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Download Spider into `spider_data/`. The trained adapter is not in this repository:
create it with `prepare_data.py` and `train_colab.py`, then place it in `adapter/`.

| File | Purpose |
|---|---|
| `baseline.py` | Score the base model |
| `prepare_data.py` | Build training and validation data |
| `train_colab.py` | QLoRA training (Colab) |
| `finetuned.py` | Score the fine-tuned model |
| `self_correct.py` | Retry crashed queries |
| `app.py` | Demo: `streamlit run app.py` |