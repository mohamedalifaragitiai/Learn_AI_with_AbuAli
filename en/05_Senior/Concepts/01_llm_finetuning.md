# LLM Fine-tuning: LoRA, QLoRA, and PEFT

## Overview

Fine-tuning adapts a pre-trained LLM to a specific domain or task. While full fine-tuning updates all model parameters, **parameter-efficient fine-tuning (PEFT)** methods update only a small fraction, drastically reducing compute and memory requirements.

---

## When to Fine-tune vs When to Use RAG

| Criterion | Fine-tuning | RAG |
|-----------|-------------|-----|
| Task | Style, format, behavior change | Knowledge retrieval |
| Data freshness | Static knowledge OK | Needs up-to-date info |
| Data size | Hundreds to thousands of examples | Large document corpus |
| Latency | Single model call | Retrieval + generation |
| Cost | High upfront, low per-query | Low upfront, higher per-query |

**Rule of thumb:** Use RAG when the model needs access to external knowledge. Use fine-tuning when the model needs to behave differently (tone, format, domain-specific reasoning).

---

## Full Fine-tuning

Updates every parameter in the model.

- **Pros:** Maximum flexibility, best possible quality
- **Cons:** Requires massive GPU memory (2x model size for optimizer states), risk of catastrophic forgetting, expensive

**Memory requirement for a 7B model:**
- Model weights (fp16): ~14 GB
- Optimizer states (Adam): ~28 GB
- Gradients: ~14 GB
- **Total: ~56 GB+ VRAM**

---

## LoRA (Low-Rank Adaptation)

LoRA freezes the pre-trained weights and injects trainable low-rank decomposition matrices into each target layer.

### How It Works

For a weight matrix `W` of shape `(d, k)`:
- Instead of updating `W` directly, LoRA learns two small matrices: `A` (d x r) and `B` (r x k)
- The update is: `W' = W + A * B` where `r << min(d, k)`
- Only `A` and `B` are trained — the original `W` stays frozen

### Key Hyperparameters

| Parameter | Description | Typical Values |
|-----------|-------------|----------------|
| `r` (rank) | Rank of the low-rank matrices | 8, 16, 32, 64 |
| `lora_alpha` | Scaling factor (effective lr = alpha/r) | 16, 32 |
| `lora_dropout` | Dropout applied to LoRA layers | 0.0 - 0.1 |
| `target_modules` | Which layers to apply LoRA to | q_proj, v_proj, etc. |

### Benefits

- **Memory:** Only ~0.1% of parameters are trainable
- **Storage:** Adapters are tiny (10-50 MB vs 14 GB for a 7B model)
- **Composability:** Multiple LoRA adapters can be swapped at inference time
- **No inference overhead:** Adapters merge into base weights for deployment

---

## QLoRA (Quantized LoRA)

QLoRA combines 4-bit quantization of the base model with LoRA adapters.

### Key Innovations

1. **NF4 (NormalFloat4):** A quantization format optimized for normally distributed neural network weights
2. **Double quantization:** Quantizes the quantization constants themselves, saving ~3 GB on a 65B model
3. **Paged optimizers:** Uses CPU memory for optimizer states when GPU memory is exhausted

### Memory Savings

| Method | 7B Model VRAM |
|--------|---------------|
| Full fine-tuning (fp16) | ~56 GB |
| LoRA (fp16 base) | ~16 GB |
| QLoRA (4-bit base) | ~6 GB |

QLoRA makes it possible to fine-tune a 7B model on a single consumer GPU (e.g., RTX 3090/4090 with 24 GB VRAM).

---

## PEFT Library

The Hugging Face PEFT library provides a unified interface for parameter-efficient fine-tuning methods.

### Supported Methods

| Method | Description |
|--------|-------------|
| LoRA | Low-rank adaptation of linear layers |
| QLoRA | LoRA with quantized base model |
| Prefix Tuning | Learnable prefix tokens prepended to each layer |
| P-Tuning v2 | Learnable prompts at every layer |
| IA3 | Learned rescaling of activations |
| AdaLoRA | Adaptive rank allocation across layers |

### Basic Usage

```python
from peft import LoraConfig, get_peft_model, TaskType

config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
)

peft_model = get_peft_model(base_model, config)
peft_model.print_trainable_parameters()
# trainable params: 4,194,304 || all params: 6,742,609,920 || trainable%: 0.0622%
```

---

## Dataset Preparation for Fine-tuning

### Instruction Format

Most fine-tuning uses instruction-response pairs:

```
### Instruction:
Summarize the following contract clause in plain English.

### Input:
The Licensee shall indemnify and hold harmless the Licensor...

### Response:
If someone sues the licensor because of how the licensee used the software...
```

### Best Practices

1. **Quality over quantity** — 1,000 high-quality examples often beat 100,000 noisy ones
2. **Diverse examples** — cover edge cases and failure modes
3. **Consistent format** — use the same prompt template throughout
4. **Validation split** — always hold out 10-20% for evaluation
5. **Deduplication** — remove near-duplicates to prevent memorization

---

## Training Tips

1. **Start with a small rank (r=8)** and increase only if quality is insufficient
2. **Use cosine learning rate schedule** with warmup
3. **Monitor validation loss** — LoRA overfits quickly on small datasets
4. **Train for 1-3 epochs** — more often causes overfitting
5. **Use gradient accumulation** to simulate larger batch sizes
6. **Apply LoRA to all attention layers** (q, k, v, o projections) for best results

---

## Evaluation After Fine-tuning

Always evaluate the fine-tuned model against:

1. **The base model** — does fine-tuning actually improve the target task?
2. **General benchmarks** — check for catastrophic forgetting (MMLU, HellaSwag)
3. **Domain-specific test set** — the real measure of success
4. **Safety benchmarks** — ensure fine-tuning hasn't introduced new failure modes

---

## Further Reading

- [LoRA paper (Hu et al., 2021)](https://arxiv.org/abs/2106.09685)
- [QLoRA paper (Dettmers et al., 2023)](https://arxiv.org/abs/2305.14314)
- [PEFT documentation](https://huggingface.co/docs/peft)
- [Practical tips for fine-tuning LLMs (Sebastian Raschka)](https://magazine.sebastianraschka.com/)

---

**Next:** [02_llm_evaluation.md](02_llm_evaluation.md) — Evaluating LLM quality with HELM, human eval, and LLM-as-judge


---

*Written by **Mohamed Ali (AbuAli)***
