---
predictable: spec
---
## Specification Details
- **ID:** SPEC-005
- **Name:** buchberger.rs

### Description
`buchberger.rs` — Buchberger. Called from `ZetaModel.train_step`, and possibly from places the call graph cannot see. At run time it reaches `Z13Eta`. REFUTED: “`BuchbergerEngine.groebner_reduce` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.” “`BuchbergerEngine.nullstellensatz_correction` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.” “`BuchbergerEngine.nullstellensatz_correction` only works when `scale` is not null.” 4 requirements: 4 violated.

### Notation

A requirement is a condition an operation needs in order not to fail in the way its own row names — an operation with several failures carries a row for each, and meeting one says nothing about the others. Some a caller supplies, others the operation establishes and checks itself. Nobody has checked the callers.

`implemented` — the operation exists in the code; every machine-written row carries it.

Tags: `[implemented, violated]` — the analysis found a case where the condition fails. Ids in the machine-managed sections below are assigned per run and are not stable references; cite the requirement's sentence.

### Analysis

#### BuchbergerEngine.groebner_reduce <!-- predictable:group -->

##### ANL-0007 [implemented, violated]
`BuchbergerEngine.groebner_reduce` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.

<!-- predictable:analysis -->

<!-- predictable:subject=BuchbergerEngine.groebner_reduce -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/buchberger.rs:84-95](../src/buchberger.rs#L84-L95)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-005/ANL-0007.md -->

#### BuchbergerEngine.nullstellensatz_correction <!-- predictable:group -->

##### ANL-0008 [implemented, violated]
`BuchbergerEngine.nullstellensatz_correction` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.

<!-- predictable:analysis -->

<!-- predictable:subject=BuchbergerEngine.nullstellensatz_correction -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/buchberger.rs:33-82](../src/buchberger.rs#L33-L82)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-005/ANL-0008.md -->

##### ANL-0009 [implemented, violated]
The divisor must not be zero.

<!-- predictable:analysis -->

<!-- predictable:subject=BuchbergerEngine.nullstellensatz_correction -->

<!-- predictable:vc=il4.arithmetic -->

<!-- predictable:sibling-vcs=il7.arithmetic -->

- **Code locations:** [src/buchberger.rs:33-82](../src/buchberger.rs#L33-L82)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-005/ANL-0009.md -->

##### ANL-0010 [implemented, violated]
`BuchbergerEngine.nullstellensatz_correction` only works when `scale` is not null.

<!-- predictable:analysis -->

<!-- predictable:subject=BuchbergerEngine.nullstellensatz_correction -->

<!-- predictable:vc=il6.null-dereference -->

- **Code locations:** [src/buchberger.rs:33-82](../src/buchberger.rs#L33-L82)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-005/ANL-0010.md -->
