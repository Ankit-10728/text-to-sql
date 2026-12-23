"""Score the fine-tuned model on Spider dev, with the same prompt and scoring as the baseline."""
import argparse
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from baseline import MODEL, evaluate

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_finetuned(adapter):
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16)
    # fold the trained LoRA weights into the model
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload().to(DEVICE)
    model.eval()

    def generate(schema, question):
        messages = [
            {"role": "system", "content": "You write SQLite queries. Reply with one SQL query only."},
            {"role": "user", "content": f"Schema:\n{schema}\n\nQuestion: {question}"},
        ]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        return tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

    return generate


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="spider_data")
    p.add_argument("--adapter", default="adapter")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    evaluate(a.data, load_finetuned(a.adapter), a.limit, out_file="finetuned_predictions.jsonl")