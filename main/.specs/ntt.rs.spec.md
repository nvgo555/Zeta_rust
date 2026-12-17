---
predictable: spec
---
## Specification Details
- **ID:** SPEC-001
- **Name:** ntt.rs

### Description
`ntt.rs` — Ntt. Called from `ErrorCache.spectral_correction` and `zeta_rs.main`, and possibly from places the call graph cannot see. At run time it reaches `Z13Eta`. REFUTED: “`Ntt.conv` only works when 0 is at most `i` and `i` is less than the `length` of `a_ntt`.” “`Ntt.ntt_mut` only works when 0 is at most `n` and `n` is less than the `length` of `NTT_SCALAR`.” 2 requirements: 2 violated. 5 stated failures.

### Notation

A requirement is a condition an operation needs in order not to fail in the way its own row names — an operation with several failures carries a row for each, and meeting one says nothing about the others. Some a caller supplies, others the operation establishes and checks itself. Nobody has checked the callers.

`implemented` — the operation exists in the code; every machine-written row carries it.

Tags: `[implemented, violated]` — the analysis found a case where the condition fails.
`[implemented, stated-failure]` — the operation is stated to fail with a named error — a behaviour it has, and one this analysis did not settle as prevented. Ids in the machine-managed sections below are assigned per run and are not stable references; cite the requirement's sentence.

### Requirements

#### Ntt.intt <!-- predictable:group -->

##### REQ-0001 [implemented, stated-failure]
Calling `intt` can fail with the error `Panic`.

<!-- predictable:inferred -->

<!-- predictable:subject=Ntt.intt -->

- **Code locations:** [src/ntt.rs:70-88](../src/ntt.rs#L70-L88)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-001/REQ-0001.md -->

#### Ntt.ntt_mut <!-- predictable:group -->

##### REQ-0002 [implemented, stated-failure]
Calling `ntt_mut` can fail with the error `Panic`.

<!-- predictable:inferred -->

<!-- predictable:subject=Ntt.ntt_mut -->

- **Code locations:** [src/ntt.rs:48-61](../src/ntt.rs#L48-L61)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-001/REQ-0002.md -->

#### Ntt.conv <!-- predictable:group -->

##### REQ-0003 [implemented, stated-failure]
Calling `conv` can be rejected with the error "Panic" — it delegates to `intt`, which enforces that precondition.

<!-- predictable:inferred -->

<!-- predictable:subject=Ntt.conv -->

- **Code locations:** [src/ntt.rs:91-100](../src/ntt.rs#L91-L100)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-001/REQ-0003.md -->

##### REQ-0004 [implemented, stated-failure]
Calling `conv` can be rejected with the error "Panic" — it delegates to `ntt_mut`, which enforces that precondition.

<!-- predictable:inferred -->

<!-- predictable:subject=Ntt.conv -->

- **Code locations:** [src/ntt.rs:91-100](../src/ntt.rs#L91-L100)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-001/REQ-0004.md -->

#### Ntt.ntt <!-- predictable:group -->

##### REQ-0005 [implemented, stated-failure]
Calling `ntt` can be rejected with the error "Panic" — it delegates to `ntt_mut`, which enforces that precondition.

<!-- predictable:inferred -->

<!-- predictable:subject=Ntt.ntt -->

- **Code locations:** [src/ntt.rs:63-68](../src/ntt.rs#L63-L68)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-001/REQ-0005.md -->

### Analysis

#### Ntt.conv <!-- predictable:group -->

##### ANL-0036 [implemented, violated]
`Ntt.conv` only works when 0 is at most `i` and `i` is less than the `length` of `a_ntt`.

<!-- predictable:analysis -->

<!-- predictable:subject=Ntt.conv -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/ntt.rs:91-100](../src/ntt.rs#L91-L100)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-001/ANL-0036.md -->

#### Ntt.ntt_mut <!-- predictable:group -->

##### ANL-0037 [implemented, violated]
`Ntt.ntt_mut` only works when 0 is at most `n` and `n` is less than the `length` of `NTT_SCALAR`.

<!-- predictable:analysis -->

<!-- predictable:subject=Ntt.ntt_mut -->

<!-- predictable:vc=il2.bounds -->

- **Code locations:** [src/ntt.rs:48-61](../src/ntt.rs#L48-L61)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-001/ANL-0037.md -->
