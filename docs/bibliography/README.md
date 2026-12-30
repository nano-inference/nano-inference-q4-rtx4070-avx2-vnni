# Bibliography and Scientific Context Registry

This directory stores one file per entry (`BIB-<NNN>.md`) and serves as a **present-only rich context source** for `Nano Inference` (`Qwen4-35B-A3B-UD-Q4_K_XL` + `DFlash2` on a single 12 GiB RTX 4070 `AD104` / `sm_89`, Intel Core `i5-12600K` `AVX2/AVX-VNNI`, 64 GiB DDR5-4800, PCIe 4.0 x8, Linux). The index is [docs/BIBLIOGRAPHY.md](../BIBLIOGRAPHY.md).

Git history records past experiments and removed code. Documentation and bibliography entries describe only the **current state** of the engine: active models, verified source paths, active kernels, hardware ceilings, and open research concepts compatible with current invariants.

Where to look:
- Active subsystem map, entry index, and open research directions: [docs/BIBLIOGRAPHY.md](../BIBLIOGRAPHY.md).
- Active fixed defects, hardware ceilings, and disproved optimization hypotheses: [docs/DEFECTS.md](../DEFECTS.md).
- Architecture, execution flows, 200k memory layout, and operational caveats: [docs/ARCHITECTURE_FLOWS.md](../ARCHITECTURE_FLOWS.md).

## Provenance Tags

Every factual claim in an entry carries one of these tags:
- `STANDARD_REFERENCE`: a published paper, textbook, or vendor manual cited from standard literature. Unless noted otherwise, page, DOI, and equation numbers are omitted when the primary document is not stored in this workspace.
- `VERIFIED_SOURCE_CODE`: a formula, block layout, kernel structure, dispatch threshold, or invariant read directly from current source files in `/projects/nano`, naming the exact file path.
- `MEASURED_LOCAL`: a number measured on the target RTX 4070 / `i5-12600K` Linux system using the active `nano-server`, `nano-perplexity`, `ctest`, `test-tiled-mulmat`, or `test-backend-ops` binaries.
- `DERIVED`: calculated from hardware specifications, source code, or measured values. A projected speed is `DERIVED`, never `MEASURED_LOCAL`.
- `ASSUMED`: a modeling assumption scoped to `Qwen4-35B-A3B-UD-Q4_K_XL` + `DFlash2` at `-c 204800`.
- `WEB_VERIFIED`: a cited external page whose title and identifier were checked when the entry was authored. Numbers from external papers reflect the authors' hardware.
- `CANDIDATE`: an open idea or unimplemented mechanism compatible with current engine invariants.

Wording rules:
- Compiler output (register counts, spills, instruction counts) is not a measurement of end-to-end speed.
- Claims of `KL = 0`, `bit-exact`, or `lossless` require comparison against a named reference (`nano-perplexity --kl-divergence`, `test-backend-ops`, or `NANO_SPEC_TAPE_TEXT=1`). Otherwise state that the method is lossless in exact arithmetic.

## Rules for Entries

1. One file `BIB-<NNN>.md`, starting on line 1 with `## BIB-<NNN> - <Title>`. The title names the topic concisely with no speeds and no exclamation marks.
2. Plain ASCII prose throughout, with no non-ASCII bytes and no ASCII arrows (`->`) outside KaTeX (`$\to$`) or fenced code blocks.
3. Standard section structure in every file:
   - `**Reference:**`
   - `**Status:**` (provenance bullets)
   - KaTeX equations (`$...$` or `$$...$$`) with a symbol table (`| Symbol | Meaning | Unit |`)
   - `**Validity:**`
   - `**Adaptations:**`
   - `**Implementation:**` (verified existing paths in `/projects/nano` only)
   - `**Checks:**`
   - `**Related:**` (existing `BIB-<NNN>` and `DEF-<NNN>` IDs only)
4. Numeric `BIB` and `DEF` IDs are stable and never renumbered or reused when obsolete entries are deleted.
5. Do not add historical changelogs, deleted file paths, obsolete model/quant benchmarks, or `Correction` history stacks; update entries in place so each file directly represents the current codebase.
6. Before proposing a kernel or scheduling change, check [docs/DEFECTS.md](../DEFECTS.md) to avoid repeating documented `WONTFIX` constraints or disproved hypotheses.

## Index Columns

`| ID | Topic | Scope | Evidence |`

- `Topic`: concise present-state description (no speeds).
- `Scope`: `cuda`, `spec`, `model`, `quant`, `kv`, or `method`.
- `Evidence`: short form of the provenance tags above (`ref`, `code`, `measured`, `derived`, `assumed`, `web`, `candidate`).
