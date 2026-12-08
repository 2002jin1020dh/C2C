"""
train_lora.py — Qwen3-VL QLoRA 파인튜닝 (차트 이미지 → matplotlib 코드)

  python train_lora.py --data data --out runs/qwen3vl4b_lora
  (RTX 4070 Ti 12GB 기준: 4bit NF4 + LoRA r=16, batch 2 x accum 8)

핵심
  - 비전 인코더(ViT)·merger는 동결, 언어모델의 attention/MLP linear 층에만 LoRA
  - 프롬프트(이미지+지시문) 토큰은 loss에서 제외 → 답변(코드) 토큰만 학습
"""
import argparse
import json
import os

# transformers 5.x는 기본으로 Hub 커널(liger)을 당겨오는데 triton이 필요 → Windows에서 로드 실패.
# transformers import 전에 꺼야 함 (4.x는 이 변수를 무시하므로 호환 안전).
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig,
                          Trainer, TrainingArguments)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from common import PROMPT, load_image

IGNORE = -100


class ChartDataset(Dataset):
    def __init__(self, data_dir, split, limit=None):
        self.dir = data_dir
        with open(os.path.join(data_dir, f"{split}.jsonl"), encoding="utf-8") as f:
            self.rows = [json.loads(l) for l in f]
        if limit:
            self.rows = self.rows[:limit]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return {"image": load_image(os.path.join(self.dir, r["image"])), "code": r["code"]}


class Collator:
    def __init__(self, processor, max_len):
        self.p = processor
        self.max_len = max_len
        # "<|im_start|>assistant\n" — 이 토큰열 '다음'부터가 정답(코드)
        self.resp_ids = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def _resp_start(self, ids):
        n = len(self.resp_ids)
        for s in range(len(ids) - n, -1, -1):
            if ids[s:s + n] == self.resp_ids:
                return s + n
        return None

    def __call__(self, batch):
        texts, images = [], []
        for b in batch:
            msgs = [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]},
                {"role": "assistant", "content": [{"type": "text", "text": b["code"]}]},
            ]
            texts.append(self.p.apply_chat_template(msgs, tokenize=False))
            images.append(b["image"])
        # 주의: truncation 하면 이미지 토큰 수가 어긋나 에러 → 자르지 않고 길이 초과 샘플은 경고만
        enc = self.p(text=texts, images=images, padding=True, return_tensors="pt")
        if enc["input_ids"].shape[1] > self.max_len:
            print(f"[warn] seq len {enc['input_ids'].shape[1]} > max_len {self.max_len}")
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = IGNORE
        for i in range(labels.shape[0]):
            ids = enc["input_ids"][i].tolist()
            s = self._resp_start(ids)
            if s is None:
                labels[i, :] = IGNORE
            else:
                labels[i, :s] = IGNORE
        enc["labels"] = labels
        return enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/qwen3vl4b_lora")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=1536)
    ap.add_argument("--limit", type=int, default=None, help="디버그용 샘플 수 제한")
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--no_4bit", action="store_true", help="CPU 디버그용 (bitsandbytes 미사용)")
    a = ap.parse_args()

    use_cuda = torch.cuda.is_available()
    processor = AutoProcessor.from_pretrained(a.model)
    processor.tokenizer.padding_side = "right"

    kw = {}
    if not a.no_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        kw["device_map"] = {"": 0}
    model = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=torch.bfloat16, attn_implementation="sdpa", **kw)

    if not a.no_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    lcfg = LoraConfig(
        r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        # 언어모델 층만 (비전 타워 모듈명은 qkv/proj/linear_fc 라서 매칭 안 됨)
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
    )
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    train_ds = ChartDataset(a.data, "train", a.limit)
    val_ds = ChartDataset(a.data, "val", min(a.limit or 10**9, 100))

    # transformers 5.x 에서 warmup_ratio 가 제거됨 → 스텝 수로 직접 계산 (4.x/5.x 호환)
    import math
    steps_per_epoch = math.ceil(len(train_ds) / (a.bs * a.accum))
    total_steps = a.max_steps if a.max_steps > 0 else math.ceil(a.epochs * steps_per_epoch)
    warmup_steps = max(1, int(0.03 * total_steps))
    print(f"train={len(train_ds)} val={len(val_ds)} total_steps={total_steps} warmup={warmup_steps}")

    args = TrainingArguments(
        output_dir=a.out,
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        per_device_train_batch_size=a.bs,
        per_device_eval_batch_size=a.bs,
        gradient_accumulation_steps=a.accum,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.0,
        bf16=use_cuda,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
        remove_unused_columns=False,
        # Windows는 spawn 방식이라 worker>0이면 느리거나 멈춤 → 0
        dataloader_num_workers=0 if (os.name == "nt" or not use_cuda) else 4,
        optim="paged_adamw_8bit" if not a.no_4bit else "adamw_torch",
        use_cpu=not use_cuda,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=Collator(processor, a.max_len))
    trainer.train()

    final = os.path.join(a.out, "final_adapter")
    model.save_pretrained(final)
    processor.save_pretrained(final)
    with open(os.path.join(a.out, "log_history.json"), "w", encoding="utf-8") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    print("saved:", final)


if __name__ == "__main__":
    main()
