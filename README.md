<div align="center">

<img src="assets/banner.png" alt="GPT-2 (124M) From Scratch Banner" width="100%" />

# Developing GPT-2 (124M) From Scratch

**A clean, modular PyTorch implementation of OpenAI's GPT-2 (124M) decoder-only Transformer — trained from scratch on 10B tokens of FineWeb-Edu and benchmarked on HellaSwag.**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Parameters](https://img.shields.io/badge/Parameters-124M-38BDF8?style=for-the-badge)](#model-architecture)
[![Dataset](https://img.shields.io/badge/Dataset-FineWeb--Edu%2010B-8B5CF6?style=for-the-badge)](#dataset-fineweb-edu-10b-tokens)
[![HellaSwag](https://img.shields.io/badge/HellaSwag-30.86%25%20Acc-10B981?style=for-the-badge)](#training--evaluation-results)
[![Open In Colab](https://img.shields.io/badge/Colab-Notebook-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Yug-dev0/Building-GPT2-124M/blob/main/notebooks/Developing_GPT2.ipynb)

**Author:** Yug Patel · **GitHub:** [@Yug-dev0](https://github.com/Yug-dev0) · **Email:** [yug.dev04@gmail.com](mailto:yug.dev04@gmail.com)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Model Architecture](#model-architecture)
- [Dataset: FineWeb-Edu 10B Tokens](#dataset-fineweb-edu-10b-tokens)
- [Training & Evaluation Results](#training--evaluation-results)
- [Sample Text Generations](#sample-text-generations)
- [Project Structure](#project-structure)
- [Quick Start & Execution](#quick-start--execution)
- [Resuming from Checkpoints](#resuming-from-checkpoints)
- [References & Acknowledgments](#references--acknowledgments)
- [Author & Contact](#author--contact)

---

## Overview

This project builds the **GPT-2 (124M)** language model architecture from the ground up in PyTorch without relying on high-level training wrappers, walking through tokenization, sharded data loading, distributed training, evaluation, and autoregressive text generation.

### Key Highlights
- **From-Scratch Decoder-Only Transformer:** Multi-head causal self-attention (`F.scaled_dot_product_attention`), GELU-tanh MLP blocks, pre-norm residual connections, and weight-tied token embeddings (`wte` $\leftrightarrow$ `lm_head`).
- **Training Stability & Speed:** Padded vocabulary (`50,304` tokens) for hardware alignment, `bfloat16` mixed precision on CUDA, residual initialization scaling (`(2 * n_layer) ** -0.5`), global gradient norm clipping (`1.0`), and `AdamW` with linear warmup + cosine learning-rate decay.
- **Multi-GPU & Local Portability:** Supports Distributed Data Parallel (`torchrun` / NCCL) on multi-GPU nodes as well as single-GPU, Apple Silicon (`mps`), and CPU execution.
- **Pretrained Compatibility & Verification:** Includes `GPT2.from_pretrained(...)` for loading official HuggingFace GPT-2 weights and a zero-download `smoke_test.py` for instant local verification.

---

## Model Architecture

The model follows the decoder-only Transformer design introduced in *Attention Is All You Need* and *Language Models are Unsupervised Multitask Learners* (GPT-2):

<div align="center">
  <img src="assets/decoder.png" alt="GPT-2 Decoder-Only Transformer Architecture" width="680" />
</div>

### Forward Data Flow

```mermaid
flowchart LR
    A["Input Tokens (B, T)"] --> B["Token Emb (wte) + Pos Emb (wpe)"]
    B --> C["12x Transformer Block"]
    subgraph Block ["Transformer Block (Pre-Norm)"]
        direction LR
        C1["LayerNorm (ln_1)"] --> C2["Causal Self-Attention (12 Heads)"]
        C2 --> C3["+ Residual"]
        C3 --> C4["LayerNorm (ln_2)"]
        C4 --> C5["MLP (768 -> 3072 -> 768, GELU)"]
        C5 --> C6["+ Residual"]
    end
    C --> D["Final LayerNorm (ln_f)"]
    D --> E["Weight-Tied LM Head -> Logits"]
```

### Configuration (`GPTConfig`)

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `n_layer` | `12` | Number of Transformer decoder blocks |
| `n_head` | `12` | Attention heads per block (`head_dim = 64`) |
| `n_embd` | `768` | Model hidden / embedding dimension |
| `block_size` | `1024` | Maximum context window length (tokens) |
| `vocab_size` | `50,257` (`50,304` in training) | GPT-2 BPE vocabulary (padded to a multiple of 64 for GPU efficiency) |
| **Total Parameters** | **`124,475,904`** | `124,354,560` weight-decayed + `121,344` non-decayed parameters |

---

## Dataset: FineWeb-Edu 10B Tokens

To train the model from scratch, we use the **`sample-10BT`** subset of [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) — a high-quality, heavily filtered educational web corpus containing 10 billion tokens.

<div align="center">
  <img src="assets/fineweb.png" alt="FineWeb Data Filtering Pipeline" width="820" />
</div>

### Tokenization & Sharding (`data_download.py`)
- Uses OpenAI's **`tiktoken` (`gpt2`)** BPE tokenizer, delimiting every document with `<|endoftext|>`.
- Processes documents in parallel via `multiprocessing.Pool` and stores compact `uint16` NumPy `.npy` shards of **100M tokens each** (~100 shards total: shard `0` reserved for `val`, remaining shards for `train`).

---

## Training & Evaluation Results

Training was executed on an **NVIDIA A100 GPU** for 1 epoch (`19,073` steps, ~23 hours) using the training setup in [`distributed_training.py`](src/gpt2_model/distributed_training.py) and logged in [`src/gpt2_model/log/log.txt`](src/gpt2_model/log/log.txt).

<div align="center">
  <img src="assets/evaluation.png" alt="Training Loss, Validation Loss, and HellaSwag Accuracy Curves" width="900" />
</div>

### Benchmark Comparison

| Metric | Our Custom GPT-2 (124M) | Official GPT-2 (124M) | GPT-3 (124M) Baseline |
| :--- | :---: | :---: | :---: |
| **Min Training Loss** (Cross-Entropy) | **`2.7826`** | — | — |
| **Min Validation Loss** (Cross-Entropy) | **`3.0481`** | — | — |
| **HellaSwag Accuracy** (10,042 val examples) | **`0.3086`** (30.86%) | `0.2945` (29.45%) | `0.3370` (33.70%) |

> After a single epoch on FineWeb-Edu 10B, our model surpasses the official GPT-2 (124M) HellaSwag baseline (`0.3086` vs `0.2945`) while approaching GPT-3 (124M) (`0.3370`). Additional training epochs can push performance further.

### Training Hyperparameters

| Setting | Value |
| :--- | :--- |
| **Total Batch Size** | `524,288` tokens (`2^19`, ~0.5M tokens/step) |
| **Micro-Batch × Context** | `B = 64`, `T = 1024` (with gradient accumulation) |
| **Optimizer** | `AdamW` (`betas=(0.9, 0.95)`, `eps=1e-8`, `weight_decay=0.1`) |
| **LR Schedule** | Linear warmup (`715` steps) + Cosine decay (`max_lr=6e-4` → `min_lr=6e-5`) |
| **Gradient Clipping** | Global norm clipped at `1.0` |
| **Precision** | `bfloat16` autocast (`cuda`) + `high` float32 matmul precision |

---

## Sample Text Generations

Below are sample completions produced by the custom-trained checkpoint (saved in [`src/gpt2_model/generated_samples.txt`](src/gpt2_model/generated_samples.txt) and logged during evaluation):

<details open>
<summary><strong>Prompt 1:</strong> <code>"Once upon a time in a distant galaxy,"</code></summary>

> *"Once upon a time in a distant galaxy, the Milky Way was the brightest and most populated galaxy in the Universe. By far the largest galaxy is NGC 631, which has a diameter of 13 million light-years."*
>
> *"NGC 631 is a star-forming region consisting of a cluster of stars that is about the size of our planet and which is currently undergoing a rapid increase in its size. This area is where the stars at NGC 631 are currently being formed."*

</details>

<details>
<summary><strong>Prompt 2:</strong> <code>"The secret to happiness is"</code></summary>

> *"The secret to happiness is to be free from all desire or urge to change."*
>
> *"This is an important aspect of our happiness, and a necessary part of our goal to have joy. It is one of our major gifts for life."*
>
> *"Our happiness depends on our ability to understand and accept the world that we live in. Our happiness depends on our ability to enjoy life."*

</details>

<details>
<summary><strong>Prompt 3:</strong> <code>"In the year 2050, artificial intelligence has"</code></summary>

> *"In the year 2050, artificial intelligence has the potential to transform our lives by offering advanced healthcare, real-time trading, and real-time data that can improve healthcare and reduce healthcare costs."*
>
> *"We have the ability to create new healthcare technologies that are affordable and accessible to all patients. This technology can help ensure that patients receive the care that is needed for them to improve their health."*

</details>

---

## Project Structure

```text
developing-gpt2-124M-from-scratch-main/
├── assets/
│   ├── banner.png                    # Repository hero banner
│   ├── decoder.png                   # GPT-2 decoder architecture diagram
│   ├── fineweb.png                   # FineWeb filtering pipeline diagram
│   └── evaluation.png                # Loss & HellaSwag accuracy plots
├── notebooks/
│   └── Developing_GPT2.ipynb         # Detailed walkthrough & Colab notebook
├── src/gpt2_model/
│   ├── config.py                     # GPTConfig dataclass
│   ├── self_attention.py             # CausalSelfAttention (FlashAttention)
│   ├── feed_forward.py               # GELU MLP feed-forward network
│   ├── transformer_block.py          # Pre-norm Transformer Block
│   ├── architecture.py               # GPT2 model, weight tying, HF loader, optimizer setup
│   ├── lr_decay.py                   # Warmup + cosine decay learning rate schedule
│   ├── data_download.py              # FineWeb-Edu 10B downloader & uint16 shard writer
│   ├── data_loader.py                # DDP-aware streaming token shard loader
│   ├── distributed_training.py       # Single/multi-GPU DDP training loop
│   ├── evaluation.py                 # HellaSwag benchmark runner
│   ├── completion_loss_evaluator.py  # Masked completion likelihood scorer
│   ├── load_generate.py              # Checkpoint / pretrained inference & text generation
│   ├── smoke_test.py                 # Fast local end-to-end verification script
│   ├── requirements.txt              # Python dependencies
│   ├── generated_samples.txt         # Sample generation outputs
│   └── log/log.txt                   # Full A100 training & evaluation log
├── karpathy_LICENSE.txt              # MIT License (Andrej Karpathy)
├── OpenAI_LICENSE.txt                # Modified MIT License (OpenAI GPT-2)
└── README.md
```

---

## Quick Start & Execution

### 1. Create Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r src/gpt2_model/requirements.txt
```

### 2. Run Local Verification & Text Generation

Run the zero-dataset smoke test (verifies architecture, `DataLoader`, backward pass, `AdamW` step, and evaluator on `cuda`, `mps`, or `cpu`):

```bash
python src/gpt2_model/smoke_test.py
```

Generate text samples (loads `final_gpt2_124m.pt` if present, or automatically falls back to pretrained HuggingFace `gpt2` weights):

```bash
python src/gpt2_model/load_generate.py --max-tokens 60
```

You can also pass a custom prompt or checkpoint:

```bash
python src/gpt2_model/load_generate.py --prompt "Transformers revolutionized AI because" --max-tokens 100 --temperature 0.8
```

### 3. Full Dataset Training & HellaSwag Benchmark *(Cloud / A100 GPU Recommended)*

```bash
# 1. Download and tokenize FineWeb-Edu (10B tokens into uint16 shards)
python src/gpt2_model/data_download.py

# 2. Train on a single GPU
python src/gpt2_model/distributed_training.py

# 3. Or train across multiple GPUs using PyTorch DDP
torchrun --nproc_per_node=NUM_GPUS src/gpt2_model/distributed_training.py

# 4. Run HellaSwag evaluation
python src/gpt2_model/evaluation.py
```

> A full step-by-step mathematical and implementation walkthrough is also available in [`notebooks/Developing_GPT2.ipynb`](notebooks/Developing_GPT2.ipynb).

---

## Resuming from Checkpoints

Checkpoints (`final_gpt2_124m.pt` / `log/model_XXXXX.pt`) store all state required to resume training or run inference:

```python
checkpoint = {
    'model': raw_model.state_dict(),      # Model weights and parameters
    'config': raw_model.config,           # GPTConfig instance
    'step': step,                         # Current training step
    'val_loss': val_loss_accum.item(),    # Validation loss at checkpoint
    'optimizer': optimizer.state_dict(),  # AdamW optimizer state
}
```

---

## References & Acknowledgments

- **Attention Is All You Need** — Vaswani et al., 2017 ([arXiv:1706.03762](https://arxiv.org/abs/1706.03762))
- **Language Models are Unsupervised Multitask Learners (GPT-2)** — Radford et al., 2019
- **Language Models are Few-Shot Learners (GPT-3)** — Brown et al., 2020
- **HellaSwag: Can a Machine Really Finish Your Sentence?** — Zellers et al., 2019 ([arXiv:1905.07830](https://arxiv.org/abs/1905.07830))
- **Special Thanks:** Andrej Karpathy's *Neural Networks: Zero to Hero* / *build-nanogpt* series.
- **Licenses:** Third-party code notices are preserved in [OpenAI_LICENSE.txt](OpenAI_LICENSE.txt) and [karpathy_LICENSE.txt](karpathy_LICENSE.txt).

---

## Author & Contact

<div align="center">

**Yug Patel**  
[![GitHub](https://img.shields.io/badge/GitHub-Yug--dev0-181717?style=flat-square&logo=github)](https://github.com/Yug-dev0)
[![Email](https://img.shields.io/badge/Gmail-yug.dev04%40gmail.com-EA4335?style=flat-square&logo=gmail&logoColor=white)](mailto:yug.dev04@gmail.com)

</div>
