---
predictable: spec
---
## Specification Details
- **ID:** SPEC-008
- **Name:** gqm.rs

### Description
`gqm.rs` — Gqm. Called from `ZetaModel.train_step`, and possibly from places the call graph cannot see. At run time it reaches `Ntt` and `Z13Eta`. `ErrorCache` carries `k`, `rho` and `step`. REFUTED: “`ErrorCache.absorb` only works when 0 is at most 0 and 0 is less than the `length` of the value of `shape`(`corr`).” “`ErrorCache.spectral_correction` only works when 0 is at most `i_2` and `i_2` is less than the `length` of `diag`.” “`ErrorCache.spectral_correction` only works when `n` is at most the `length` of `diag`.” “`ErrorCache.spectral_correction` only works when `n` is not equal to 0.” 5 requirements: 5 violated.

### Notation

A requirement is a condition an operation needs in order not to fail in the way its own row names — an operation with several failures carries a row for each, and meeting one says nothing about the others. Some a caller supplies, others the operation establishes and checks itself. Nobody has checked the callers.

`implemented` — the operation exists in the code; every machine-written row carries it.

Tags: `[implemented, violated]` — the analysis found a case where the condition fails. Ids in the machine-managed sections below are assigned per run and are not stable references; cite the requirement's sentence.

### Analysis

#### ErrorCache.absorb <!-- predictable:group -->

##### ANL-0017 [implemented, violated]
`ErrorCache.absorb` only works when 0 is at most 0 and 0 is less than the `length` of the value of `shape`(`corr`).

<!-- predictable:analysis -->

<!-- predictable:subject=ErrorCache.absorb -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/gqm.rs:22-91](../src/gqm.rs#L22-L91)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-008/ANL-0017.md -->

##### ANL-0018 [implemented, violated]
The divisor must not be zero.

<!-- predictable:analysis -->

<!-- predictable:subject=ErrorCache.absorb -->

<!-- predictable:vc=il9.arithmetic -->

<!-- predictable:sibling-vcs=il14.arithmetic -->

- **Code locations:** [src/gqm.rs:22-91](../src/gqm.rs#L22-L91)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-008/ANL-0018.md -->

#### ErrorCache.spectral_correction <!-- predictable:group -->

##### ANL-0019 [implemented, violated]
`ErrorCache.spectral_correction` only works when 0 is at most `i_2` and `i_2` is less than the `length` of `diag`.

<!-- predictable:analysis -->

<!-- predictable:subject=ErrorCache.spectral_correction -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/gqm.rs:93-132](../src/gqm.rs#L93-L132)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-008/ANL-0019.md -->

##### ANL-0020 [implemented, violated]
`ErrorCache.spectral_correction` only works when `n` is at most the `length` of `diag`.

<!-- predictable:analysis -->

<!-- predictable:subject=ErrorCache.spectral_correction -->

<!-- predictable:vc=il2.slice-range -->

- **Code locations:** [src/gqm.rs:93-132](../src/gqm.rs#L93-L132)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-008/ANL-0020.md -->

##### ANL-0021 [implemented, violated]
`ErrorCache.spectral_correction` only works when `n` is not equal to 0.

<!-- predictable:analysis -->

<!-- predictable:subject=ErrorCache.spectral_correction -->

<!-- predictable:vc=il3.arithmetic -->

- **Code locations:** [src/gqm.rs:93-132](../src/gqm.rs#L93-L132)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-008/ANL-0021.md -->
