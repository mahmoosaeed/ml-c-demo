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
