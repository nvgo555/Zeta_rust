---
predictable: spec
---
## Specification Details
- **ID:** SPEC-003
- **Name:** attention.rs

### Description
`attention.rs` — Attention. This project's call graph records DIRECT calls only, so a function passed to a container, destructured into an exported binding, or reached through a dynamic lookup is not one it can see. Within that limit it records no call to this module. At least one of its operations is exported. At run time it reaches `HilbertEta`, `SylvesterProjectors`, `Z13Eta` and `linear`. `SpectralAttention` carries `step`, `wq_dom`, `wk_dom`, `wv_dom`, `wq_sub`, `wk_sub`, `wv_sub` and `wo`. REFUTED: “`SpectralAttention.forward` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.” 2 requirements: 2 violated.

### Notation

A requirement is a condition an operation needs in order not to fail in the way its own row names — an operation with several failures carries a row for each, and meeting one says nothing about the others. Some a caller supplies, others the operation establishes and checks itself. Nobody has checked the callers.

`implemented` — the operation exists in the code; every machine-written row carries it.

Tags: `[implemented, violated]` — the analysis found a case where the condition fails. Ids in the machine-managed sections below are assigned per run and are not stable references; cite the requirement's sentence.

### Analysis

#### SpectralAttention.forward <!-- predictable:group -->

##### ANL-0004 [implemented, violated]
`SpectralAttention.forward` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.

<!-- predictable:analysis -->

<!-- predictable:subject=SpectralAttention.forward -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/attention.rs:35-97](../src/attention.rs#L35-L97)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-003/ANL-0004.md -->

##### ANL-0005 [implemented, violated]
The value used here must not be null.

<!-- predictable:analysis -->

<!-- predictable:subject=SpectralAttention.forward -->

<!-- predictable:vc=il4.null-dereference -->

- **Code locations:** [src/attention.rs:35-97](../src/attention.rs#L35-L97)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-003/ANL-0005.md -->
