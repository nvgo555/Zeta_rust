---
predictable: spec
---
## Specification Details
- **ID:** SPEC-010
- **Name:** linear.rs

### Description
`linear.rs` — Linear. Called from `SpectralAttention.forward`, and possibly from places the call graph cannot see. At run time it reaches `Z13Eta`. REFUTED: “`linear.alg_dropout` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.” “`linear.born_norm` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.” “`linear.laplacian` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.” “`linear.ring_attend` only works when 0 is at most 0 and 0 is less than the `length` of `shape_a`.” and 1 more. 7 requirements: 7 violated.

### Notation

A requirement is a condition an operation needs in order not to fail in the way its own row names — an operation with several failures carries a row for each, and meeting one says nothing about the others. Some a caller supplies, others the operation establishes and checks itself. Nobody has checked the callers.

`implemented` — the operation exists in the code; every machine-written row carries it.

Tags: `[implemented, violated]` — the analysis found a case where the condition fails. Ids in the machine-managed sections below are assigned per run and are not stable references; cite the requirement's sentence.

### Analysis

#### linear.alg_dropout <!-- predictable:group -->

##### ANL-0023 [implemented, violated]
`linear.alg_dropout` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.

<!-- predictable:analysis -->

<!-- predictable:subject=linear.alg_dropout -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/linear.rs:89-104](../src/linear.rs#L89-L104)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-010/ANL-0023.md -->

##### ANL-0024 [implemented, violated]
The divisor must not be zero.

<!-- predictable:analysis -->

<!-- predictable:subject=linear.alg_dropout -->

<!-- predictable:vc=il4.arithmetic -->

- **Code locations:** [src/linear.rs:89-104](../src/linear.rs#L89-L104)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-010/ANL-0024.md -->

#### linear.born_norm <!-- predictable:group -->

##### ANL-0025 [implemented, violated]
`linear.born_norm` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.

<!-- predictable:analysis -->

<!-- predictable:subject=linear.born_norm -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/linear.rs:26-38](../src/linear.rs#L26-L38)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-010/ANL-0025.md -->

#### linear.laplacian <!-- predictable:group -->

##### ANL-0026 [implemented, violated]
`linear.laplacian` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.

<!-- predictable:analysis -->

<!-- predictable:subject=linear.laplacian -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/linear.rs:62-76](../src/linear.rs#L62-L76)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-010/ANL-0026.md -->

#### linear.ring_attend <!-- predictable:group -->

##### ANL-0027 [implemented, violated]
`linear.ring_attend` only works when 0 is at most 0 and 0 is less than the `length` of `shape_a`.

<!-- predictable:analysis -->

<!-- predictable:subject=linear.ring_attend -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/linear.rs:40-60](../src/linear.rs#L40-L60)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-010/ANL-0027.md -->

#### linear.ring_lin <!-- predictable:group -->

##### ANL-0028 [implemented, violated]
`linear.ring_lin` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.

<!-- predictable:analysis -->

<!-- predictable:subject=linear.ring_lin -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/linear.rs:6-24](../src/linear.rs#L6-L24)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-010/ANL-0028.md -->

#### linear.w_seed <!-- predictable:group -->

##### ANL-0029 [implemented, violated]
The divisor must not be zero.

<!-- predictable:analysis -->

<!-- predictable:subject=linear.w_seed -->

<!-- predictable:vc=il1.arithmetic -->

- **Code locations:** [src/linear.rs:78-87](../src/linear.rs#L78-L87)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-010/ANL-0029.md -->
