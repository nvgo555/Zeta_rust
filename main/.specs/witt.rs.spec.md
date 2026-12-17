---
predictable: spec
---
## Specification Details
- **ID:** SPEC-014
- **Name:** witt.rs

### Description
`witt.rs` — Witt. Called from `ZetaModel.train_step` and `zeta_rs.main`, and possibly from places the call graph cannot see. At run time it reaches `Z13Eta`. `WittVector` carries `prec` and `data`. REFUTED: “`WittVector.wadd` only works when 0 is at most `i` and `i` is less than the `length` of the `data` of `x`.” “`WittVector.wmul` only works when 0 is at most `i` and `i` is less than the `length` of the `data` of `x`.” 7 requirements: 4 violated, 3 verified.

### Notation

A requirement is a condition an operation needs in order not to fail in the way its own row names — an operation with several failures carries a row for each, and meeting one says nothing about the others. Some a caller supplies, others the operation establishes and checks itself. Nobody has checked the callers.

`implemented` — the operation exists in the code; every machine-written row carries it.

Tags: `[implemented, verified]` — the operation checks this and refuses when it fails.
`[implemented, violated]` — the analysis found a case where the condition fails. Ids in the machine-managed sections below are assigned per run and are not stable references; cite the requirement's sentence.

### Analysis

#### WittVector.from_ring <!-- predictable:group -->

##### ANL-0058 [implemented, verified]
`WittVector.from_ring` only works when 0 is at most 0 and 0 is less than the `length` of `data`.

<!-- predictable:analysis -->

<!-- predictable:subject=WittVector.from_ring -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/witt.rs:24-30](../src/witt.rs#L24-L30)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-014/ANL-0058.md -->

#### WittVector.to_ring <!-- predictable:group -->

##### ANL-0059 [implemented, verified]
`WittVector.to_ring` only works when 0 is at most 0 and 0 is less than the `length` of the `data` of the `WittVector`.

<!-- predictable:analysis -->

<!-- predictable:subject=WittVector.to_ring -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/witt.rs:32-38](../src/witt.rs#L32-L38)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-014/ANL-0059.md -->

#### WittVector.wadd <!-- predictable:group -->

##### ANL-0060 [implemented, violated]
`WittVector.wadd` only works when 0 is at most `i` and `i` is less than the `length` of the `data` of `x`.

<!-- predictable:analysis -->

<!-- predictable:subject=WittVector.wadd -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/witt.rs:41-59](../src/witt.rs#L41-L59)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-014/ANL-0060.md -->

##### ANL-0061 [implemented, violated]
The divisor must not be zero.

<!-- predictable:analysis -->

<!-- predictable:subject=WittVector.wadd -->

<!-- predictable:vc=il6.arithmetic -->

<!-- predictable:sibling-vcs=il8.arithmetic -->

- **Code locations:** [src/witt.rs:41-59](../src/witt.rs#L41-L59)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-014/ANL-0061.md -->

#### WittVector.wmul <!-- predictable:group -->

##### ANL-0062 [implemented, violated]
`WittVector.wmul` only works when 0 is at most `i` and `i` is less than the `length` of the `data` of `x`.

<!-- predictable:analysis -->

<!-- predictable:subject=WittVector.wmul -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/witt.rs:74-119](../src/witt.rs#L74-L119)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-014/ANL-0062.md -->

##### ANL-0063 [implemented, violated]
The divisor must not be zero.

<!-- predictable:analysis -->

<!-- predictable:subject=WittVector.wmul -->

<!-- predictable:vc=il39.arithmetic -->

<!-- predictable:sibling-vcs=il41.arithmetic -->

- **Code locations:** [src/witt.rs:74-119](../src/witt.rs#L74-L119)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-014/ANL-0063.md -->

##### ANL-0064 [implemented, verified]
`WittVector.wmul` only works when 0 is at most 0 and 0 is less than the `length` of `exact`.

<!-- predictable:analysis -->

<!-- predictable:subject=WittVector.wmul -->

<!-- predictable:vc=il23.bounds -->

- **Code locations:** [src/witt.rs:74-119](../src/witt.rs#L74-L119)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-014/ANL-0064.md -->
