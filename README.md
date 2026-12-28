# ml_c_demo — ML & Transformer Foundations in Pure C11

Zero-dependency C11 implementations (standard library + `-lm` only) progressing from basic probabilistic models to a 2-layer, 2-head GPT engine with **KV Cache** and checksum-verified binary weight serialization. Every program compiles cleanly with:

```sh
clang -std=c11 -Wall -Wextra -Werror -O2 <file>.c -o <file> -lm
```

*(Verified on Android Termux / ARM64 with `clang` and on Linux with `gcc`.)*

## Progression

| File | What it implements | Verified Result (Termux ARM64) |
| :--- | :--- | :--- |
| `ml_foundations.c` | Bayes' theorem, decision tree, Bayesian network (`Rain/WetGrass`), linear regression (GD), single-neuron `AND` | `P(A|B)=0.1667`, `APPROVE`, `0.4131`, `13.0000`, `AND(1,1)=0.9716` |
| `xor_mlp.c` | `2-2-1` MLP (sigmoid + BCE backprop) for non-linearly separable `XOR` | Loss `0.814512 -> 0.001016` (5000 epochs); all 4 cases correct |
| `mlp_softmax.c` | `2-6-3` MLP with He init, `ReLU`, numerically stable `Softmax`, and Cross-Entropy | Loss `1.094147 -> 0.000396` (2000 epochs); `12/12 (100.0%)` |
| `mlp_adam.c` | Adds `Adam` optimizer, `Train/Val` split, FNV-1a verified `model.bin`, and `--infer` mode | `Train 12/12` (`0.000788`), `Val 6/6` (`0.003663`), `model.bin` `344 B` |
| `micro_attention.c` | Single causal `Q/K/V` Self-Attention head with residual connection & analytical backprop | Loss `2.224898 -> 0.000472`; generates `"hello world!"` from `'h'` |
| `mini_gpt.c` | 1-block Pre-Norm Mini-GPT (`RMSNorm` + Causal Attention + `FFN/ReLU` + temperature sampling) | Loss `2.231468 -> 0.000322` (400 epochs); generates `"hello world!"` |
| `gpt_engine.c` | 2-layer, 2-head GPT (`d_model=16`, `block=16`), `Adam`, corpus training, `gpt.bin`, and **KV Cache** | Loss `2.778644 -> 0.044753`; `KV Cache` exact match (`YES`), **`7.64x`** faster (`187.59 ms -> 24.55 ms`, 500x17 tokens) |

## Quick Run

```sh
printf "audit repos. lock secrets. ship clean code." > corpus.txt
clang -std=c11 -Wall -Wextra -Werror -O2 gpt_engine.c -o gpt_engine -lm
./gpt_engine --train corpus.txt --epochs 250 --save gpt.bin

clang -std=c11 -Wall -Wextra -Werror -O2 mlp_adam.c -o mlp_adam -lm
./mlp_adam
./mlp_adam --infer 0.40 0.70
```

## Notes

- All PRNGs are deterministic LCGs for cross-platform reproducibility. Last-bit FNV-1a checksums of saved `.bin` weights may differ slightly between ARM64 (`bionic`) and x86_64 (`glibc`) due to `exp`/`log` libm rounding.
- This repository is an educational engineering reference, not a production ML framework.

## License

MIT

## GPT Engine v3 (C11 | Commit `297f64c`)

Single-file pure C11 autoregressive Transformer engine (`gpt_engine.c`, stdlib + `-lm` only):
- **Architecture:** 3 layers / 4 heads / `d_model=32` / `d_head=8` / `d_ff=64` / `block_size=32` (`27,200` params)
- **Modern components:** Pre-Norm `RMSNorm`, Rotary Positional Embeddings (`RoPE`), `GELU` FFN, `AdamW` + Linear Warmup / Cosine LR schedule, Global L2 gradient clipping (`1.0`), deterministic `xorshift64*` PRNG
- **Inference & safety:** Pre-RoPE `KV Cache` (exact bit-level parity inside the 32-token window), `Greedy` / `Temperature` / `Top-K` / `Top-P` sampling, `GPT3` v3 binary format with FNV-1a 64-bit integrity checksum, built-in `--gradcheck` and `--test`

### Verified Termux ARM64 Benchmarks (`clang -std=c11 -Werror -Wpedantic -O2`)

| Check / Metric | Result |
|---|---|
| Compiler warnings (`-Wall -Wextra -Werror -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Wundef`) | 0 warnings, 0 errors |
| Adversarial self-test (`--test`) | `ALL PASSED` (`0 failures`, in-window `kv_parity_max_diff=0.00e+00`) |
| Finite-difference gradcheck (`--gradcheck`) | `PASSED` (`max_rel_err=1.00e-07`, 14 checks across all 3 layers) |
| Training (120 epochs, `vocab=33`, `train=1251`, `val=138`) | `train_loss`: `3.609862 -> 0.897489`, `val_loss`: `3.567098 -> 1.015403` (`17.34 s`) |
| Checkpoint (`GPT3` v3) | `217,673 bytes` (`fnv1a64=89a606f43dd37320`), verified via `--infer` reload |
| Generation benchmark (`100 x 32 tok`) | `naive=1470.10 ms (2,177 tok/s)` vs `kv_cache=88.15 ms (36,304 tok/s)` (**`16.68x` speedup**) |

> *Engineering note:* `gpt_engine.c` is an auditable, zero-dependency C11 research/educational engine (27.2K parameters), not a replacement for production multi-billion-parameter LLMs. Sliding-window KV eviction past `block_size=32` is approximate across multiple RoPE layers and verified for finite stability.

## Hardening Update: v3.1 (`7cecfb6`)

Adversarial hardening applied to `gpt_engine.c` (compiled cleanly with 15 strict Clang flags on Termux ARM64, zero warnings):

- **Checkpoint validation**: Rejects `NaN`/`Inf` weights and duplicate vocabulary entries in `save_gpt` and `load_gpt`, even when the file checksum is valid.
- **Bounds & numeric guards**: Added `NULL` and `max_out <= 0` guards in `generate_kv` and `generate_naive`; hardened `softmax_vec` (`n <= 0` and non-finite sum fallback) and `sample_token` (non-finite/zero cumulative guard).
- **Strict CLI & I/O checks**: Rejects leading whitespace in `parse_*_strict` and `+/-` in `parse_u64_strict`; added `fflush(fp)` before `ftell(fp)` and `feof`/`ferror` trailing-byte and `load_corpus` error checks.
- **Verified gates (Termux ARM64 Clang `-O2`)**: `--test` passed (`kv_parity_max_diff=0.00e+00`), `--gradcheck` passed (`max_rel_err=1.00e-07`, 14 checks), `preflight_ok: true` (`19` files, `0` findings).
