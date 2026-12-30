# Perplexity and KL-Divergence Tool (`nano-perplexity`)

`nano-perplexity` (`tools/perplexity/perplexity.cpp`) evaluates model perplexity (PPL) over a text corpus and measures token-level logit divergence (KL divergence) against a saved baseline binary logit file.

In Nano Inference, it serves as the primary numerical parity gate to confirm that kernel, memory-layout, and runtime changes preserve model output distributions exactly.

## How It Works

1. **Perplexity mode:** Evaluates negative log-likelihood across fixed chunks of size `--ctx-size` (over the second half of each chunk unless `--ppl-stride > 0` selects strided evaluation). Perplexity is `exp(mean NLL)`.
2. **Baseline logit recording:** Passing `--save-all-logits FILE` writes quantized 16-bit scaled logit distributions per evaluated token to `FILE` in binary format.
3. **KL-divergence comparison:** Passing `--kl-divergence-base FILE --kl-divergence` compares the current build or model against the saved baseline logits and computes divergence and probability-shift metrics.

## Build

```bash
cmake --build build --target nano-perplexity -j
```

Binary path: `./build/bin/nano-perplexity`.

## Usage

### Record Reference Logits

```bash
./build/bin/nano-perplexity \
    -m /path/to/Qwen4-35B-A3B-UD-Q4_K_XL.gguf \
    -f /path/to/corpus.txt \
    -c 512 -b 512 -ub 512 --chunks 8 \
    -ctk q8_0 -ctv q8_0 -fa on \
    -cmoe -lm dio -lzm off --moe-cache-mib 7530 \
    --save-all-logits ref.kld
```

### Verify Parity Against Reference Logits

```bash
./build/bin/nano-perplexity \
    -m /path/to/Qwen4-35B-A3B-UD-Q4_K_XL.gguf \
    -f /path/to/corpus.txt \
    -c 512 -b 512 -ub 512 --chunks 8 \
    -ctk q8_0 -ctv q8_0 -fa on \
    -cmoe -lm dio -lzm off --moe-cache-mib 7530 \
    --kl-divergence-base ref.kld --kl-divergence
```

When comparing two builds on the same untouched model and corpus (for example, `text`, `code`, and `math` domains), expect:
- `Mean KLD = 0.000000`
- `Same top p = 100.000%`

## Key CLI Options

| Flag | Notes |
|---|---|
| `-m FNAME` | Model GGUF path. |
| `-f FNAME` | Input UTF-8 corpus file. |
| `-c, --ctx-size N` | Evaluation window size in tokens (must be `> 0`; corpus must contain at least `2 * N` tokens). |
| `-b, --batch-size N` / `-ub, --ubatch-size N` | Logical and physical batch sizes. |
| `--chunks N` | Maximum number of evaluation chunks to process. |
| `--ppl-stride N` | Stride for strided perplexity calculation (`0` = default half-window mode). |
| `--ppl-output-type <0\|1>` | Output formatting mode for perplexity reporting. |
| `--save-all-logits, --kl-divergence-base FNAME` | Output path when recording logits, or input path when comparing. |
| `--kl-divergence` | Compute KL divergence and probability metrics against `--kl-divergence-base`. |

## Reported KL-Divergence Metrics

- **Mean / percentiles of KLD:** Token-wise KL divergence relative to the baseline distribution (`0` means identical).
- **PPL ratio, log-ratio, and delta PPL:** Propagated from token-level NLL differences.
- **Mean / percentiles / RMS delta-p:** Shift in probability assigned to the ground-truth token.
- **Pearson correlation:** Correlation between baseline and test probabilities on target tokens.
- **Same top p:** Percentage of tokens where both runs assign the highest probability to the exact same token.

## Caveats and Pitfalls

- **Large binary logit files:** Saving full-vocab logits across long corpora (`248,320` vocab tokens per position) consumes tens of GiB on disk. Bound `--chunks` when running quick parity checks.
- **16-bit logit storage precision:** Baseline logit files store logits as scaled 16-bit unsigned integers rather than raw FP32 values. Comparing two identical runs shows exact `0.000000` only when both runs match the same reference quantization path.
- **Context length requirement:** Non-strided evaluation requires at least `2 * n_ctx` tokens in `-f`; shorter inputs exit with an error.
- **Not comparable across tokenizers:** Perplexity numbers depend on tokenization and corpus formatting and should only be compared across identical model vocabularies and input files.
