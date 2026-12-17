---
predictable: spec
---
## Specification Details
- **ID:** SPEC-006
- **Name:** constants.rs

### Description
`constants.rs` — Constants. Called from `PAdicKernel.strong_triangle_inequality` and `zeta_rs.delta_max`, and possibly from places the call graph cannot see. At run time it reaches `Z13Eta`. `ETA_POW` carries `__private_field`; `ETA_IPOW` carries `__private_field`; and 6 more shapes. REFUTED: “`constants.val_13` only works when 0 is at most `d` and `d` is less than the `length` of `VAL_LUT`.” 1 requirement: 1 violated.

### Notation

A requirement is a condition an operation needs in order not to fail in the way its own row names — an operation with several failures carries a row for each, and meeting one says nothing about the others. Some a caller supplies, others the operation establishes and checks itself. Nobody has checked the callers.

`implemented` — the operation exists in the code; every machine-written row carries it.

Tags: `[implemented, violated]` — the analysis found a case where the condition fails. Ids in the machine-managed sections below are assigned per run and are not stable references; cite the requirement's sentence.

### Analysis

#### constants.val_13 <!-- predictable:group -->

##### ANL-0011 [implemented, violated]
`constants.val_13` only works when 0 is at most `d` and `d` is less than the `length` of `VAL_LUT`.

<!-- predictable:analysis -->

<!-- predictable:subject=constants.val_13 -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/constants.rs:127-139](../src/constants.rs#L127-L139)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-006/ANL-0011.md -->
