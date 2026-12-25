# Build a DeepSeek model from scratch

Twelve days of PyTorch, written out in full. Days 1 to 12 are in the repo.

Day 1 is a decoder-only transformer: causal self-attention, pre-norm blocks, and a loop that samples the next token. Day 2 keeps the keys and values, so the next token does not rebuild them. Day 3 shares those keys across query heads. Four key heads, two, or one: grouped-query attention down to multi-query attention. Day 4 puts position into the query and the key by rotating them, so the score depends on the gap between two tokens. Day 5 stores a short summary of each token instead of a full key and value per head, and rebuilds the heads when scoring. Day 6 splits the feed-forward into shared experts that always run and routed experts that a token only partly wakes. A bias, not an extra loss, nudges the routing toward a fair share. Day 7 puts latent attention, RMSNorm, and that mixture into one model that can write a continuation. Day 8 keeps the next-token loss and adds two further guesses along the same sentence, used while training. Day 9 turns TinyStories into GPT-2 token ids, trains that model, and runs the block linear layers through tile-wise FP8. Day 10 cuts that training step across four pipeline stages. A micro-batch walks the stages, the gradient walks back, and the update still matches a single-machine run. DualPipe then feeds the pipe from both ends, so a GPU can work on one stream while the other stream's communication is in flight. Day 11 scores a finished reply with a check a clerk could do, samples a group of replies to the same prompt, and updates the policy with GRPO. The group mean is the baseline, so there is no critic network. Day 12 trains a teacher that writes a short reasoning trace, distills that teacher into a smaller student, and talks to the student from a tiny CLI.

This is the code for a 12-part Medium series. The model keeps the DeepSeek architecture: latent attention, a mixture of experts, multi-token prediction, FP8, and GRPO. The code, the notes, and the choices around data and training are written for this series.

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
Day 10   DualPipe
            pipeline stages, micro-batches, both ends of the pipe
Day 11   GRPO
            a checkable reward, a group of replies, no critic
Day 12   Distillation and a CLI
            teacher traces, a smaller student, then a conversation
```

## Roadmap

| Day | Code | What it covers | Medium |
| --- | --- | --- | --- |
| 01 | [`day-01-baseline-gpt/mini_gpt.ipynb`](./day-01-baseline-gpt/mini_gpt.ipynb) | Causal self-attention, a pre-norm block, and the autoregressive loop | [You built an LLM. Now teach it to think](https://medium.com/@Yash_Bhardwaj/you-built-an-llm-now-teach-it-to-actually-think-deepseek-r1-from-scratch-in-12-days-353b71f8d04d) |
| 02 | [`day-02-KV- cache/kv_cache_gpt.ipynb`](./day-02-KV-%20cache/kv_cache_gpt.ipynb) | KV cache, and the trade between speed and memory | not published |
| 03 | [`day-03-mqa-gqa/mqa_gqa.ipynb`](./day-03-mqa-gqa/mqa_gqa.ipynb) | Multi-query attention and grouped-query attention | not published |
| 04 | [`day-04-rope-embedding/rope.ipynb`](./day-04-rope-embedding/rope.ipynb) | Rotary position embeddings | not published |
| 05 | [`day-05-multi-latent-attention/mla.ipynb`](./day-05-multi-latent-attention/mla.ipynb) | Multi-head latent attention, and RoPE on the position piece only | not published |
| 06 | [`day-06-mixture-of-experts/deepseek_moe.ipynb`](./day-06-mixture-of-experts/deepseek_moe.ipynb) | Shared experts, routed experts, and aux-loss-free balancing | not published |
| 07 | [`day-07-mini-deepseek-assembly/mini_deepseek.ipynb`](./day-07-mini-deepseek-assembly/mini_deepseek.ipynb) | MLA, DeepSeek-MoE, and RMSNorm in one model | not published |
| 08 | [`day-08-multi-token-prediction/mtp.ipynb`](./day-08-multi-token-prediction/mtp.ipynb) | Multi-token prediction and its training loss | not published |
| 09 | [`day-09-fp8-quantization-and-pretraining/fp8_pretrain.ipynb`](./day-09-fp8-quantization-and-pretraining/fp8_pretrain.ipynb) | TinyStories, the GPT-2 tokenizer, FP8, and a training loop | not published |
| 10 | [`day-10-dualpipe-parallelism/dualpipe.ipynb`](./day-10-dualpipe-parallelism/dualpipe.ipynb) | Pipeline stages, the bubble, and DualPipe from both ends | not published |
| 11 | [`day-11-grpo-reinforcement-learning/grpo.ipynb`](./day-11-grpo-reinforcement-learning/grpo.ipynb) | Group Relative Policy Optimization, with a reward that can be checked | not published |
| 12 | [`day-12-distillation-and-inference/distill.ipynb`](./day-12-distillation-and-inference/distill.ipynb) | Distillation from a teacher into a smaller student, and a CLI | not published |

## Run

```bash
pip install -r requirements.txt
```

None of the notebooks load trained weights.

Day 1 prints a parameter count and the shapes. Four prompt tokens plus 10 new ones is a row of length 14. The ids are draws from a random model.

```bash
jupyter notebook day-01-baseline-gpt/mini_gpt.ipynb
```

Day 2 runs the same prompt twice, once rebuilding the keys and once reading them from the cache. The two rows of ids match. The print is the time for each, and the cache size.

```bash
jupyter notebook "day-02-KV- cache/kv_cache_gpt.ipynb"
```

Day 3 runs one model four ways: 8 key heads, 4, 2, and 1. The parameter count barely moves. The cache drops with the key heads, from 3180 KB down to 397.5 KB on this setup.

```bash
jupyter notebook day-03-mqa-gqa/mqa_gqa.ipynb
```

Day 4 turns one arrow by hand, then checks that a gap of 3 gives the same dot product at the start of the sequence and a hundred tokens later. A short attention pass shows the cache growing from 5 keys to 6.

```bash
jupyter notebook day-04-rope-embedding/rope.ipynb
```

Day 5 counts the cache for three tokens by hand, 18 numbers against 192, then runs 512 tokens. The multi-head cache is 2048 KB. The latent cache is 160 KB, 12.8 times smaller, for one layer.

```bash
jupyter notebook day-05-multi-latent-attention/mla.ipynb
```

Day 6 scores four experts by hand, then shows a bias changing who gets picked without changing the mix weights. On 256 tokens, a token uses 40.2% of the stored expert parameters. The same batch is routed for 25 steps, and the counts move because the bias moves.

```bash
jupyter notebook day-06-mixture-of-experts/deepseek_moe.ipynb
```

Day 7 writes 64 tokens after a 12-token prompt. The row is 76. The latent cache for that row is 95 KB. A plain multi-head cache for the same row is 608 KB, 6.4 times larger. The ids are random, because nothing is trained.

```bash
jupyter notebook day-07-mini-deepseek-assembly/mini_deepseek.ipynb
```

Day 8 shifts one sentence through the main guess and two further guesses, then runs one training step. The three losses sit near 10.8, the total matches the weighted formula, and the backward pass reaches the trunk and both extra heads.

```bash
jupyter notebook day-08-multi-token-prediction/mtp.ipynb
```

Day 9 tokenizes one sentence, loads 300 TinyStories, and shows one loud number flattening a shared FP8 scale. Then it trains for 120 steps. The loss starts near 14.3 and ends near 6.3. The continuation after training is still a short demo, not a finished model.

```bash
jupyter notebook day-09-fp8-quantization-and-pretraining/fp8_pretrain.ipynb
```

Day 10 walks one window through four stages, then runs eight micro-batches. The pipelined loss matches the single-machine loss, 6.417176, and the largest gradient difference is 0. The same match holds after the micro-batches are split into two DualPipe streams. The GPipe and 1F1B grids for four GPUs and four micro-batches both leave 42.9% of the slots idle. DualPipe fills from both ends, and one steady clock shows each GPU busy on both directions. The run is a one-process simulation. It does not launch four GPUs.

```bash
jupyter notebook day-10-dualpipe-parallelism/dualpipe.ipynb
```

Day 11 grades four handwritten replies to `7+5=`. The rewards are 1, 0, 1, 0, and the advantages are +1, -1, +1, -1. A short warmup lifts greedy accuracy to 0.89. Then 120 GRPO steps run. The mean group reward moves from 0.60 on the first 30 steps to 0.77 on the last 30. Greedy accuracy after the run is 0.93. The task is one-digit addition, small enough to grade by eye.

```bash
jupyter notebook day-11-grpo-reinforcement-learning/grpo.ipynb
```

Day 12 trains a teacher on traces such as `(7+8)*4=`. The teacher has 454,176 parameters. The student has 79,536, 5.7 times smaller. Before distillation the student accuracy is 0.00. After 250 distillation steps the student accuracy is 0.85, close to the teacher's 0.88 on the same kind of prompts. The student is also faster on that 40-prompt check. Three CLI turns then write the two-step trace and the boxed answer.

```bash
jupyter notebook day-12-distillation-and-inference/distill.ipynb
```

Day 9 is the first day that uses `tiktoken` and TinyStories. Days 10 to 12 stay on PyTorch only.

```bash
git clone https://github.com/Bunny-dev24/reasoning-model-from-scratch.git
cd reasoning-model-from-scratch
```

## Stack

PyTorch only, as plain tensor operations. The model is not built from Hugging Face `transformers` classes. Day 9 adds the GPT-2 tokenizer through `tiktoken`, and trains on TinyStories so the run fits on one machine. `datasets` is only the loader for that corpus. Day 10 simulates pipeline stages on one process. It does not launch a multi-GPU job. Day 11 uses a tiny digit tokenizer and a checkable sum, so the GRPO loop fits on one machine. Day 12 uses a tiny trace tokenizer, a teacher, a student, and a CLI turn.

## Reference

*Build a DeepSeek Model (From Scratch)*. Dr. Raj Abhijit Dandekar, Rajat Dandekar, Naman Dwivedi, and Sreedath Panat. Manning.

The shared part is the technology and the architecture. The implementation and the writeups are this series. The book is not covered by the license below.

## License

The code and the notebooks in this repository are [MIT](./LICENSE).
