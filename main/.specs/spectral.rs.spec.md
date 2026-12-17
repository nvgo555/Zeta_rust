---
predictable: spec
---
## Specification Details
- **ID:** SPEC-013
- **Name:** spectral.rs

### Description
`spectral.rs` — Spectral. Called from `AxiomVerifier.verify_all`, `PAdicKernel.build_tree`, `PAdicKernel.tree_attend` and `SpectralAttention.forward`, and possibly from places the call graph cannot see. At run time it reaches `Z13Eta`. REFUTED: “`spectral.proj` only works when 0 is at most 0 and 0 is less than the `length` of the `0` of `x`.” 5 requirements: 5 violated.

### Notation

A requirement is a condition an operation needs in order not to fail in the way its own row names — an operation with several failures carries a row for each, and meeting one says nothing about the others. Some a caller supplies, others the operation establishes and checks itself. Nobody has checked the callers.

`implemented` — the operation exists in the code; every machine-written row carries it.

Tags: `[implemented, violated]` — the analysis found a case where the condition fails. Ids in the machine-managed sections below are assigned per run and are not stable references; cite the requirement's sentence.

### Analysis

#### S3Galois.apply <!-- predictable:group -->

##### ANL-0053 [implemented, violated]
The index must be within the bounds of what it indexes.

<!-- predictable:analysis -->

<!-- predictable:subject=S3Galois.apply -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/spectral.rs:67-69](../src/spectral.rs#L67-L69)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-013/ANL-0053.md -->

#### S3Galois.compose_indices <!-- predictable:group -->

##### ANL-0054 [implemented, violated]
The index must be within the bounds of what it indexes.

<!-- predictable:analysis -->

<!-- predictable:subject=S3Galois.compose_indices -->

<!-- predictable:vc=il1.bounds -->

<!-- predictable:sibling-vcs=il2.bounds -->

- **Code locations:** [src/spectral.rs:71-73](../src/spectral.rs#L71-L73)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-013/ANL-0054.md -->

#### spectral.proj <!-- predictable:group -->

##### ANL-0055 [implemented, violated]
`spectral.proj` only works when 0 is at most 0 and 0 is less than the `length` of the `0` of `x`.

<!-- predictable:analysis -->

<!-- predictable:subject=spectral.proj -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/spectral.rs:9-16](../src/spectral.rs#L9-L16)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-013/ANL-0055.md -->

#### spectral.t3n <!-- predictable:group -->

##### ANL-0056 [implemented, violated]
The divisor must not be zero.

<!-- predictable:analysis -->

<!-- predictable:subject=spectral.t3n -->

<!-- predictable:vc=il1.arithmetic -->

- **Code locations:** [src/spectral.rs:22-24](../src/spectral.rs#L22-L24)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-013/ANL-0056.md -->

##### ANL-0057 [implemented, violated]
The index must be within the bounds of what it indexes.

<!-- predictable:analysis -->

<!-- predictable:subject=spectral.t3n -->

<!-- predictable:vc=il2.bounds -->

- **Code locations:** [src/spectral.rs:22-24](../src/spectral.rs#L22-L24)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-013/ANL-0057.md -->
