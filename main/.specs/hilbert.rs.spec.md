---
predictable: spec
---
## Specification Details
- **ID:** SPEC-009
- **Name:** hilbert.rs

### Description
`hilbert.rs` — Hilbert. Called from `SpectralAttention.forward`, and possibly from places the call graph cannot see. At run time it reaches `Z13Eta`. REFUTED: “`HilbertEta.layer_norm` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.” 1 requirement: 1 violated.

### Notation

A requirement is a condition an operation needs in order not to fail in the way its own row names — an operation with several failures carries a row for each, and meeting one says nothing about the others. Some a caller supplies, others the operation establishes and checks itself. Nobody has checked the callers.

`implemented` — the operation exists in the code; every machine-written row carries it.

Tags: `[implemented, violated]` — the analysis found a case where the condition fails. Ids in the machine-managed sections below are assigned per run and are not stable references; cite the requirement's sentence.

### Analysis

#### HilbertEta.layer_norm <!-- predictable:group -->

##### ANL-0022 [implemented, violated]
`HilbertEta.layer_norm` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.

<!-- predictable:analysis -->

<!-- predictable:subject=HilbertEta.layer_norm -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/hilbert.rs:23-39](../src/hilbert.rs#L23-L39)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-009/ANL-0022.md -->
