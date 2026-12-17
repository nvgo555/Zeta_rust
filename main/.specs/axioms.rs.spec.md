---
predictable: spec
---
## Specification Details
- **ID:** SPEC-004
- **Name:** axioms.rs

### Description
`axioms.rs` — Axioms. Called from `zeta_rs.main`, and possibly from places the call graph cannot see. At run time it reaches `SylvesterProjectors`, `Z13Eta` and `spectral`. REFUTED: “`AxiomVerifier.verify_all` only works when 0 is at most 0 and 0 is less than the `length` of `T3_POW`.” 1 requirement: 1 violated.

### Notation

A requirement is a condition an operation needs in order not to fail in the way its own row names — an operation with several failures carries a row for each, and meeting one says nothing about the others. Some a caller supplies, others the operation establishes and checks itself. Nobody has checked the callers.

`implemented` — the operation exists in the code; every machine-written row carries it.

Tags: `[implemented, violated]` — the analysis found a case where the condition fails. Ids in the machine-managed sections below are assigned per run and are not stable references; cite the requirement's sentence.

### Analysis

#### AxiomVerifier.verify_all <!-- predictable:group -->

##### ANL-0006 [implemented, violated]
`AxiomVerifier.verify_all` only works when 0 is at most 0 and 0 is less than the `length` of `T3_POW`.

<!-- predictable:analysis -->

<!-- predictable:subject=AxiomVerifier.verify_all -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/axioms.rs:8-60](../src/axioms.rs#L8-L60)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-004/ANL-0006.md -->
