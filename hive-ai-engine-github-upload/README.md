# Hive AI

**Hive AI** is a multi-source internet scanner and hardware-adaptive open-weight AI assistant. It scans **Wikipedia**, **YouTube transcripts**, and **public websites**, indexes everything into a hybrid **SQLite FTS5 + NumPy vector Knowledge Base**, answers questions with inline citations, and exports clean JSONL datasets for **LoRA / QLoRA fine-tuning** across all 3 hardware tiers.

---

## 3 Hardware-Adaptive Model Tiers

Performance scales automatically based on your detected hardware (or any tier/model you select explicitly):

| Tier ID | Hardware Requirement | Selectable Models | Retrieval Budget | Fine-Tuning Strategy | Expected Quality & Speed |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`cpu`** | CPU only, 8–16 GB RAM | `smollm2-360m`, **`qwen2.5-0.5b`** *(default)*, `qwen2.5-1.5b` | `top_k=4`, `2,800` chars | CPU LoRA (`fp32`, `r=8`, `seq=512`) | Fast setup anywhere; concise grounded answers |
| **`gpu-mid`** | NVIDIA GPU 6–12 GB VRAM | **`qwen2.5-3b`** *(default)*, `llama3.2-3b`, `phi3.5-mini` | `top_k=6`, `5,500` chars | 4-bit QLoRA (`r=16`, `seq=1024`) | Strong synthesis, accurate citations, quick QLoRA |
| **`gpu-high`** | NVIDIA GPU 16+ GB VRAM / Colab / Cloud | **`qwen2.5-7b`** *(default)*, `llama3.1-8b`, `qwen2.5-14b` | `top_k=10`, `11,000` chars | 4-bit QLoRA / bf16 LoRA (`r=32`, `seq=2048`) | Best multi-source reasoning & long-context accuracy |

---

## Quickstart

### 1. Check your system & available models
```powershell
$env:PYTHONPATH="src"
python -m hive_ai doctor
python -m hive_ai tiers
```

### 2. Scan Wikipedia, YouTube & Public Websites
```powershell
python -m hive_ai scan "retrieval augmented generation" --sources wikipedia,youtube,web --max-per-source 3
```
You can also scan specific URLs directly:
```powershell
python -m hive_ai scan "custom docs" --urls "https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture)"
```

### 3. Ask Questions (Auto-selects Tier & Backend)
```powershell
# Uses Ollama automatically if running, otherwise grounded extractive synthesis
python -m hive_ai ask "How does RAG reduce hallucinations?"

# Override tier or model explicitly
python -m hive_ai ask "Compare LoRA and QLoRA" --tier gpu-mid --model qwen2.5-3b

# Scan live before answering
python -m hive_ai ask "Latest breakthroughs in fusion energy" --live
```

### 4. Connect Ollama for Full Local Generative Answers (Recommended)
Install [Ollama](https://ollama.com/), then pull a model matching your tier:
```powershell
# Tier 1 (CPU)
ollama pull qwen2.5:0.5b

# Tier 2 (6-12 GB GPU)
ollama pull qwen2.5:3b

# Tier 3 (16+ GB GPU)
ollama pull qwen2.5:7b
```
`hive-ai ask` detects Ollama automatically when running on `http://localhost:11434`.

### 5. Launch the Streamlit Web UI
```powershell
streamlit run app.py
```

---

## Fine-Tuning Your Own Model (LoRA / QLoRA)

1. **Export your scanned knowledge to JSONL:**
   ```powershell
   python -m hive_ai export-dataset --format messages
   ```
   This writes `data/datasets/messages/train.jsonl` and `val.jsonl`.

2. **Preview a hardware-matched training plan (no GPU needed):**
   ```powershell
   python -m hive_ai train --tier gpu-mid --train-file data/datasets/messages/train.jsonl --val-file data/datasets/messages/val.jsonl --dry-run
   ```

3. **Run training:**
   - **Local GPU:** Install `pip install -r requirements-train.txt` (Python 3.11/3.12 recommended for `bitsandbytes` + CUDA), then run `hive-ai train` without `--dry-run`.
   - **Free Cloud GPU:** Upload `train.jsonl` and `val.jsonl` to `notebooks/finetune_colab.ipynb` in Google Colab, train your LoRA adapter, download it, and run:
     ```powershell
     python -m hive_ai ask "Your question" --backend hf --tier gpu-mid --adapter path/to/hive-ai-lora-gpu-mid
     ```

---

## Self-Learning Loop (Web `/chat` → Supabase → SFT + DPO Weights)

1. **Serve your local Python model to the live `/chat` web UI:**
   ```powershell
   python -m hive_ai serve --port 8000 --tier auto
   ```
   Paste `http://localhost:8000` into `/admin/training` -> **Local Python Hive AI Server**.

2. **Sync user ratings & corrections from Supabase into `train_sft.jsonl` + `train_dpo.jsonl`:**
   ```powershell
   python -m hive_ai sync-supabase --url https://YOUR_REF.supabase.co --key YOUR_SERVICE_ROLE_KEY
   ```

3. **Run SFT + DPO alignment on real user feedback (no third-party AI APIs):**
   ```powershell
   python -m hive_ai train --tier gpu-mid --train-file data/datasets/supabase/train_sft.jsonl
   python -m hive_ai train-dpo --tier gpu-mid --dpo-file data/datasets/supabase/train_dpo.jsonl --sft-adapter runs/gpu-mid-qwen2.5-3b
   ```
   *(Pass `--dry-run` on CPU to validate datasets and generate `dpo_training_plan.json`, or upload `train_dpo.jsonl` to Part 2 of `notebooks/finetune_colab.ipynb`.)*
