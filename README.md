# Build a DeepSeek model from scratch

Twelve days of PyTorch, written out in full. Day 1 is an ordinary decoder-only transformer: causal self-attention, pre-norm blocks, and a loop that samples the next token. Each later day replaces one part of that model with an idea from DeepSeek-V3 or DeepSeek-R1.

This is the code for a 12-part Medium series. The model keeps the DeepSeek architecture: latent attention, a mixture of experts, multi-token prediction, FP8, and GRPO. The code, the notes, and the choices around data and training are written for this series.


Day 1 and Day 2 are in the repo. The rest of this page is the order the series will be built in.

## What the model becomes

```text
Day 01   Standard GPT
            causal self-attention, pre-norm blocks, next-token loop
Day 02   KV cache
Day 03   Multi-query attention and grouped-query attention
Day 04   Rotary position embeddings
Day 05   Multi-head latent attention, with RoPE kept separate from the latent
Day 06   DeepSeek mixture-of-experts
            shared experts, routed experts, load balance without an aux loss
Day 07   Those pieces assembled into one Mini-DeepSeek
Day 08   Multi-token prediction
Day 09   Pre-training on TinyStories, and FP8
Day 10   DualPipe: pipeline parallelism with compute and communication overlapped
Day 11   GRPO, with a reward that can be checked
Day 12   Distill the reasoning model, and talk to it from a small CLI
```

## Roadmap

| Day | Code | What it covers | Medium |
| --- | --- | --- | --- |
| 01 | [`day-01-baseline-gpt/mini_gpt.ipynb`](./day-01-baseline-gpt/mini_gpt.ipynb) | Causal self-attention, a pre-norm block, and the autoregressive loop | [You built an LLM. Now teach it to think](https://medium.com/@Yash_Bhardwaj/you-built-an-llm-now-teach-it-to-actually-think-deepseek-r1-from-scratch-in-12-days-353b71f8d04d) |
| 02 | [`day-02-KV- cache/kv_cache_gpt.ipynb`](./day-02-KV-%20cache/kv_cache_gpt.ipynb) | KV cache, and the trade between speed and memory | not published |
| 03 | `day-03-mqa-and-gqa/` | Multi-query attention and grouped-query attention | not published |
| 04 | `day-04-rope-embeddings/` | Rotary position embeddings | not published |
| 05 | `day-05-multi-head-latent-attention/` | Multi-head latent attention, and RoPE on the part that stays uncompressed | not published |
| 06 | `day-06-mixture-of-experts/` | Shared experts, routed experts, and aux-loss-free balancing | not published |
| 07 | `day-07-mini-deepseek-assembly/` | MLA, DeepSeek-MoE, and RMSNorm in one model | not published |
| 08 | `day-08-multi-token-prediction/` | Multi-token prediction and its training loss | not published |
| 09 | `day-09-fp8-quantization-and-pretraining/` | TinyStories, the GPT-2 tokenizer, FP8, and a training loop | not published |
| 10 | `day-10-dualpipe-parallelism/` | DualPipe bidirectional pipeline parallelism | not published |
| 11 | `day-11-grpo-reinforcement-learning/` | Group Relative Policy Optimization | not published |
| 12 | `day-12-distillation-and-inference/` | Distillation, and a CLI for inference | not published |

Days 03 to 12 are folder names for code that is not written yet. They are not links.

## Run Day 1

The notebook needs PyTorch. It does not load trained weights. The token ids it prints are draws from a random model. The useful output is the parameter count and the shapes: 4 prompt tokens plus 10 new tokens is a row of length 14.

```bash
pip install -r requirements.txt
jupyter notebook day-01-baseline-gpt/mini_gpt.ipynb
```

`tiktoken` and TinyStories show up on Day 9. Day 1 does not use them.

Once this repo is on GitHub:

```bash
git clone https://github.com/<username>/deepseek-from-scratch.git
cd deepseek-from-scratch
```

## Stack

PyTorch only, as plain tensor operations. The model is not built from Hugging Face `transformers` classes. Day 9 adds the GPT-2 tokenizer through `tiktoken`, and trains on TinyStories so the run fits on one machine.

## Reference

*Build a DeepSeek Model (From Scratch)*. Dr. Raj Abhijit Dandekar, Rajat Dandekar, Naman Dwivedi, and Sreedath Panat. Manning.

The shared part is the technology and the architecture. The implementation and the writeups are this series.
