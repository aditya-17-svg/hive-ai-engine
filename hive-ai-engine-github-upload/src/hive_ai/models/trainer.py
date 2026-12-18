"""Hardware-adaptive LoRA and QLoRA fine-tuning pipeline for all 3 model tiers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from hive_ai.models.registry import ModelSpec, TierSpec


@dataclass
class TrainingPlan:
    """Resolved fine-tuning configuration and metadata for a specific tier + model."""

    tier_id: str
    tier_name: str
    model_id: str
    hf_repo: str
    method: str
    train_file: str
    val_file: str | None
    train_examples: int
    val_examples: int
    output_dir: str
    load_in_4bit: bool
    bf16: bool
    fp16: bool
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    target_modules: list[str]
    max_seq_length: int
    batch_size: int
    grad_accum_steps: int
    learning_rate: float
    num_epochs: int
    max_steps: int
    gradient_checkpointing: bool
    est_vram_gb: float


def _count_valid_jsonl(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"Training dataset file not found: {path}")
    count = 0
    with open(path, encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_no} of {path}: {exc}"
                ) from exc
            count += 1
    return count


def build_training_plan(
    tier: TierSpec,
    model: ModelSpec,
    train_file: Path | str,
    val_file: Path | str | None,
    output_dir: Path | str,
    epochs: int | None = None,
    max_steps: int | None = None,
) -> TrainingPlan:
    """Validate dataset files and build a tier-tuned LoRA/QLoRA training plan."""
    train_path = Path(train_file)
    train_count = _count_valid_jsonl(train_path)
    if train_count == 0:
        raise ValueError(f"Training file is empty: {train_path}")

    val_path: Path | None = Path(val_file) if val_file else None
    val_count = 0
    if val_path is not None and val_path.is_file():
        val_count = _count_valid_jsonl(val_path)
        if val_count == 0:
            val_path = None

    tp = tier.training
    return TrainingPlan(
        tier_id=tier.id,
        tier_name=tier.name,
        model_id=model.id,
        hf_repo=model.hf_repo,
        method=tp.method,
        train_file=str(train_path),
        val_file=str(val_path) if val_path else None,
        train_examples=train_count,
        val_examples=val_count,
        output_dir=str(Path(output_dir)),
        load_in_4bit=tp.load_in_4bit,
        bf16=tp.bf16,
        fp16=tp.fp16,
        lora_r=tp.lora_r,
        lora_alpha=tp.lora_alpha,
        lora_dropout=tp.lora_dropout,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        max_seq_length=tp.max_seq_length,
        batch_size=tp.batch_size,
        grad_accum_steps=tp.grad_accum_steps,
        learning_rate=tp.learning_rate,
        num_epochs=epochs if epochs is not None else tp.num_epochs,
        max_steps=max_steps if max_steps is not None else -1,
        gradient_checkpointing=tp.gradient_checkpointing,
        est_vram_gb=model.est_vram_gb,
    )


def _format_record(record: dict, tokenizer: object) -> str:
    """Normalize messages / alpaca / pretrain JSONL record into plain training text."""
    if "messages" in record:
        if hasattr(tokenizer, "apply_chat_template"):
            return tokenizer.apply_chat_template(
                record["messages"], tokenize=False, add_generation_prompt=False
            )
        return "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in record["messages"]
        )
    if "instruction" in record:
        inp = record.get("input", "")
        prompt = (
            f"### Instruction:\n{record['instruction']}\n"
            + (f"### Input:\n{inp}\n" if inp else "")
            + f"### Response:\n{record['output']}"
        )
        return prompt
    if "text" in record:
        return str(record["text"])
    raise ValueError(f"Unsupported training record keys: {list(record.keys())}")


def run_finetuning(plan: TrainingPlan, dry_run: bool = False) -> dict:
    """Execute LoRA/QLoRA fine-tuning, or write and return the resolved plan on dry_run."""
    out_dir = Path(plan.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_file = out_dir / "training_plan.json"
    with open(plan_file, "w", encoding="utf-8") as fh:
        json.dump(asdict(plan), fh, indent=2)

    if dry_run:
        return {
            "status": "dry_run",
            "plan_file": str(plan_file),
            "plan": asdict(plan),
        }

    try:
        import torch  # type: ignore
        from datasets import load_dataset  # type: ignore
        from peft import LoraConfig, prepare_model_for_kbit_training  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        from trl import SFTConfig, SFTTrainer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Local fine-tuning requires optional ML packages (`torch`, `transformers`, "
            "`peft`, `trl`, `datasets`, `accelerate`). Install them via "
            "`pip install -r requirements-train.txt`, or upload your exported JSONL to "
            "`notebooks/finetune_colab.ipynb` to train free on Google Colab GPU."
        ) from exc

    use_cuda = torch.cuda.is_available()
    use_4bit = plan.load_in_4bit and use_cuda

    model_kwargs: dict = {}
    if use_4bit:
        try:
            from transformers import BitsAndBytesConfig  # type: ignore

            compute_dtype = torch.bfloat16 if plan.bf16 else torch.float16
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["device_map"] = "auto"
        except ImportError as exc:
            raise RuntimeError(
                "4-bit QLoRA requires `bitsandbytes`. Install it or use `--tier cpu`."
            ) from exc
    elif use_cuda:
        model_kwargs["torch_dtype"] = torch.bfloat16 if plan.bf16 else torch.float16
        model_kwargs["device_map"] = "auto"

    tokenizer = AutoTokenizer.from_pretrained(plan.hf_repo)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(plan.hf_repo, **model_kwargs)
    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=plan.lora_r,
        lora_alpha=plan.lora_alpha,
        lora_dropout=plan.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=plan.target_modules,
    )

    data_files: dict[str, str] = {"train": plan.train_file}
    if plan.val_file:
        data_files["validation"] = plan.val_file
    dataset = load_dataset("json", data_files=data_files)
    dataset = dataset.map(
        lambda row: {"text": _format_record(row, tokenizer)},
        desc="Formatting training samples",
    )

    sft_args = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=plan.num_epochs,
        max_steps=plan.max_steps,
        per_device_train_batch_size=plan.batch_size,
        gradient_accumulation_steps=plan.grad_accum_steps,
        learning_rate=plan.learning_rate,
        bf16=plan.bf16 and use_cuda,
        fp16=plan.fp16 and use_cuda and not plan.bf16,
        gradient_checkpointing=plan.gradient_checkpointing,
        logging_steps=5,
        save_strategy="epoch",
        eval_strategy="epoch" if "validation" in dataset else "no",
        max_length=plan.max_seq_length,
        dataset_text_field="text",
        report_to=[],
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        processing_class=tokenizer,
        peft_config=lora_cfg,
    )
    train_output = trainer.train()
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    return {
        "status": "completed",
        "plan_file": str(plan_file),
        "output_dir": str(out_dir),
        "train_loss": getattr(train_output, "training_loss", None),
    }


@dataclass
class DPOTrainingPlan:
    """Resolved DPO preference-alignment configuration for a specific tier + model."""

    tier_id: str
    tier_name: str
    model_id: str
    hf_repo: str
    method: str
    dpo_file: str
    dpo_examples: int
    sft_adapter: str | None
    output_dir: str
    beta: float
    load_in_4bit: bool
    bf16: bool
    fp16: bool
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    target_modules: list[str]
    max_length: int
    max_prompt_length: int
    batch_size: int
    grad_accum_steps: int
    learning_rate: float
    num_epochs: int
    max_steps: int
    gradient_checkpointing: bool
    est_vram_gb: float


def _validate_dpo_jsonl(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"DPO dataset file not found: {path}")
    count = 0
    with open(path, encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_no} of {path}: {exc}"
                ) from exc
            if not isinstance(rec, dict):
                raise ValueError(f"Line {line_no} of {path} must be a JSON object.")
            for key in ("prompt", "chosen", "rejected"):
                val = rec.get(key)
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(
                        f"Line {line_no} of {path} is missing non-empty string field '{key}'."
                    )
            count += 1
    return count


def build_dpo_training_plan(
    tier: TierSpec,
    model: ModelSpec,
    dpo_file: Path | str,
    output_dir: Path | str,
    sft_adapter: str | None = None,
    beta: float = 0.1,
    epochs: int | None = None,
    max_steps: int | None = None,
) -> DPOTrainingPlan:
    """Validate a DPO JSONL dataset and build a tier-tuned preference training plan."""
    dpo_path = Path(dpo_file)
    dpo_count = _validate_dpo_jsonl(dpo_path)
    if dpo_count == 0:
        raise ValueError(f"DPO dataset file is empty: {dpo_path}")

    tp = tier.training
    max_len = tp.max_seq_length
    return DPOTrainingPlan(
        tier_id=tier.id,
        tier_name=tier.name,
        model_id=model.id,
        hf_repo=model.hf_repo,
        method=f"dpo_{tp.method}",
        dpo_file=str(dpo_path),
        dpo_examples=dpo_count,
        sft_adapter=sft_adapter,
        output_dir=str(Path(output_dir)),
        beta=beta,
        load_in_4bit=tp.load_in_4bit,
        bf16=tp.bf16,
        fp16=tp.fp16,
        lora_r=tp.lora_r,
        lora_alpha=tp.lora_alpha,
        lora_dropout=tp.lora_dropout,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        max_length=max_len,
        max_prompt_length=max(128, max_len // 2),
        batch_size=tp.batch_size,
        grad_accum_steps=tp.grad_accum_steps,
        learning_rate=min(tp.learning_rate, 5e-5),
        num_epochs=epochs if epochs is not None else tp.num_epochs,
        max_steps=max_steps if max_steps is not None else -1,
        gradient_checkpointing=tp.gradient_checkpointing,
        est_vram_gb=model.est_vram_gb,
    )


def run_dpo_training(plan: DPOTrainingPlan, dry_run: bool = False) -> dict:
    """Execute DPO preference alignment, or write and return the plan on dry_run."""
    out_dir = Path(plan.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_file = out_dir / "dpo_training_plan.json"
    with open(plan_file, "w", encoding="utf-8") as fh:
        json.dump(asdict(plan), fh, indent=2)

    if dry_run:
        return {
            "status": "dry_run",
            "plan_file": str(plan_file),
            "plan": asdict(plan),
        }

    try:
        import torch  # type: ignore
        from datasets import load_dataset  # type: ignore
        from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        from trl import DPOConfig, DPOTrainer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Local DPO training requires optional ML packages (`torch`, `transformers`, "
            "`peft`, `trl`, `datasets`, `accelerate`). Install them via "
            "`pip install -r requirements-train.txt`, or upload `train_dpo.jsonl` to "
            "`notebooks/finetune_colab.ipynb` to train free on Google Colab GPU."
        ) from exc

    use_cuda = torch.cuda.is_available()
    use_4bit = plan.load_in_4bit and use_cuda

    model_kwargs: dict = {}
    if use_4bit:
        try:
            from transformers import BitsAndBytesConfig  # type: ignore

            compute_dtype = torch.bfloat16 if plan.bf16 else torch.float16
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["device_map"] = "auto"
        except ImportError as exc:
            raise RuntimeError(
                "4-bit QLoRA DPO requires `bitsandbytes`. Install it or use `--tier cpu`."
            ) from exc
    elif use_cuda:
        model_kwargs["torch_dtype"] = torch.bfloat16 if plan.bf16 else torch.float16
        model_kwargs["device_map"] = "auto"

    tokenizer = AutoTokenizer.from_pretrained(plan.hf_repo)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(plan.hf_repo, **model_kwargs)
    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    if plan.sft_adapter:
        model = PeftModel.from_pretrained(model, plan.sft_adapter, is_trainable=True)
        peft_cfg = None
    else:
        peft_cfg = LoraConfig(
            r=plan.lora_r,
            lora_alpha=plan.lora_alpha,
            lora_dropout=plan.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=plan.target_modules,
        )

    dataset = load_dataset("json", data_files={"train": plan.dpo_file})["train"]
    dpo_args = DPOConfig(
        output_dir=str(out_dir),
        beta=plan.beta,
        num_train_epochs=plan.num_epochs,
        max_steps=plan.max_steps,
        per_device_train_batch_size=plan.batch_size,
        gradient_accumulation_steps=plan.grad_accum_steps,
        learning_rate=plan.learning_rate,
        bf16=plan.bf16 and use_cuda,
        fp16=plan.fp16 and use_cuda and not plan.bf16,
        gradient_checkpointing=plan.gradient_checkpointing,
        max_length=plan.max_length,
        max_prompt_length=plan.max_prompt_length,
        logging_steps=5,
        save_strategy="epoch",
        report_to=[],
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_cfg,
    )
    train_output = trainer.train()
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    return {
        "status": "completed",
        "plan_file": str(plan_file),
        "output_dir": str(out_dir),
        "train_loss": getattr(train_output, "training_loss", None),
    }
