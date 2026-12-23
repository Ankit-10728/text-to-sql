"""QLoRA fine-tuning for text-to-SQL. Run in Google Colab with a T4 GPU."""
import glob, os
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

# True = quick test on 100 examples. Set to False for the real run.
TRIAL = False

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
FOLDER = "/content/drive/MyDrive/text-to-sql"
MAX_TOKENS = 1536


def build_trainer(model, tok, folder, out, trial):
    data = load_dataset("json", data_files={"train": f"{folder}/train.jsonl", "val": f"{folder}/val.jsonl"})
    if trial:
        data["train"] = data["train"].select(range(min(100, len(data["train"]))))
        data["val"] = data["val"].select(range(min(20, len(data["val"]))))

    # drop very long schemas, so the SQL answer is never cut off
    def fits(ex):
        text = tok.apply_chat_template(ex["prompt"] + ex["completion"], tokenize=False)
        return len(tok(text).input_ids) <= MAX_TOKENS

    before = len(data["train"])
    data = data.filter(fits)
    print(f"Training on {len(data['train'])} of {before} examples")

    config = SFTConfig(
        output_dir=out,
        num_train_epochs=1 if trial else 2,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,
        learning_rate=2e-4,
        max_length=MAX_TOKENS,
        logging_steps=1 if trial else 20,
        eval_strategy="steps",
        eval_steps=5 if trial else 100,
        save_steps=5 if trial else 100,
        save_total_limit=2,
        fp16=False,
        bf16=False,
        report_to="none",
    )
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    return SFTTrainer(model=model, args=config, train_dataset=data["train"],
                      eval_dataset=data["val"], processing_class=tok, peft_config=lora)


def main():
    out = f"{FOLDER}/{'trial' if TRIAL else 'checkpoints'}"
    tok = AutoTokenizer.from_pretrained(MODEL)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=quant, dtype=torch.float32, device_map={"": 0})
    trainer = build_trainer(model, tok, FOLDER, out, TRIAL)
    # carry on from the last checkpoint if Colab disconnected
    trainer.train(resume_from_checkpoint=bool(glob.glob(f"{out}/checkpoint-*")))
    final = f"{FOLDER}/{'adapter-trial' if TRIAL else 'adapter'}"
    trainer.save_model(final)
    print("Saved fine-tuned adapter to", final)


if __name__ == "__main__":
    main()
