---
predictable: spec
---
## Specification Details
- **ID:** SPEC-011
- **Name:** model.rs

### Description
`model.rs` — Model. This project's call graph records DIRECT calls only, so a function passed to a container, destructured into an exported binding, or reached through a dynamic lookup is not one it can see. Within that limit it records no call to this module. At least one of its operations is exported. At run time it reaches `BuchbergerEngine`, `ErrorCache`, `WittVector` and `Z13Eta`. `ZetaModel` carries `v`, `d`, `n`, `step`, `prec`, `embed`, `pe`, `layers` and 5 more. REFUTED: “`ZetaModel.forward` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.” “`ZetaModel.train_step` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.” “`ZetaModel.train_step` only works when 0 is at most `p` and `p` is less than the `length` of `aw_data`.” “`ZetaModel.train_step` only works when 0 is at most `p_3` and `p_3` is less than the `length` of `aw_data_2`.” and 1 more. 6 requirements: 6 violated.

### Notation

A requirement is a condition an operation needs in order not to fail in the way its own row names — an operation with several failures carries a row for each, and meeting one says nothing about the others. Some a caller supplies, others the operation establishes and checks itself. Nobody has checked the callers.

`implemented` — the operation exists in the code; every machine-written row carries it.

Tags: `[implemented, violated]` — the analysis found a case where the condition fails. Ids in the machine-managed sections below are assigned per run and are not stable references; cite the requirement's sentence.

### Analysis

#### ZetaModel.forward <!-- predictable:group -->

##### ANL-0030 [implemented, violated]
`ZetaModel.forward` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.

<!-- predictable:analysis -->

<!-- predictable:subject=ZetaModel.forward -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/model.rs:97-151](../src/model.rs#L97-L151)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-011/ANL-0030.md -->

##### ANL-0031 [implemented, violated]
The divisor must not be zero.

<!-- predictable:analysis -->

<!-- predictable:subject=ZetaModel.forward -->

<!-- predictable:vc=il3.arithmetic -->

- **Code locations:** [src/model.rs:97-151](../src/model.rs#L97-L151)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-011/ANL-0031.md -->

#### ZetaModel.train_step <!-- predictable:group -->

##### ANL-0032 [implemented, violated]
`ZetaModel.train_step` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.

<!-- predictable:analysis -->

<!-- predictable:subject=ZetaModel.train_step -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/model.rs:155-247](../src/model.rs#L155-L247)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-011/ANL-0032.md -->

##### ANL-0033 [implemented, violated]
`ZetaModel.train_step` only works when 0 is at most `p` and `p` is less than the `length` of `aw_data`.

<!-- predictable:analysis -->

<!-- predictable:subject=ZetaModel.train_step -->

<!-- predictable:vc=il4.bounds -->

- **Code locations:** [src/model.rs:155-247](../src/model.rs#L155-L247)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-011/ANL-0033.md -->

##### ANL-0034 [implemented, violated]
`ZetaModel.train_step` only works when 0 is at most `p_3` and `p_3` is less than the `length` of `aw_data_2`.

<!-- predictable:analysis -->

<!-- predictable:subject=ZetaModel.train_step -->

<!-- predictable:vc=il6.bounds -->

- **Code locations:** [src/model.rs:155-247](../src/model.rs#L155-L247)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-011/ANL-0034.md -->

##### ANL-0035 [implemented, violated]
`ZetaModel.train_step` only works when the `last_x` of the `ZetaModel` is not null.

<!-- predictable:analysis -->

<!-- predictable:subject=ZetaModel.train_step -->

<!-- predictable:vc=il3.null-dereference -->

- **Code locations:** [src/model.rs:155-247](../src/model.rs#L155-L247)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-011/ANL-0035.md -->
