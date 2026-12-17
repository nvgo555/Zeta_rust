---
predictable: spec
---
## Specification Details
- **ID:** SPEC-012
- **Name:** ring.rs

### Description
`ring.rs` — Ring. Called from at least 33 other places in the project. `Z13Eta` carries `0`; `F169` carries `0`. REFUTED: “`F169.mul` only works when 0 is at most 0 and 0 is less than the `length` of the `0` of the `F169`.” “`Z13Eta.add` only works when 0 is at most 0 and 0 is less than the `length` of the `0` of the `Z13Eta`.” “`Z13Eta.inv` only works when 0 is at most 0 and 0 is less than the `length` of the `0` of the `Z13Eta`.” “`Z13Eta.mul` only works when 0 is at most 0 and 0 is less than the `length` of the `0` of the `Z13Eta`.” and 7 more. 15 requirements: 14 violated, 1 verified.

### Notation

A requirement is a condition an operation needs in order not to fail in the way its own row names — an operation with several failures carries a row for each, and meeting one says nothing about the others. Some a caller supplies, others the operation establishes and checks itself. Nobody has checked the callers.

`implemented` — the operation exists in the code; every machine-written row carries it.

Tags: `[implemented, verified]` — the operation checks this and refuses when it fails.
`[implemented, violated]` — the analysis found a case where the condition fails. Ids in the machine-managed sections below are assigned per run and are not stable references; cite the requirement's sentence.

### Analysis

#### F169.mul <!-- predictable:group -->

##### ANL-0038 [implemented, violated]
`F169.mul` only works when 0 is at most 0 and 0 is less than the `length` of the `0` of the `F169`.

<!-- predictable:analysis -->

<!-- predictable:subject=F169.mul -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/ring.rs:140-146](../src/ring.rs#L140-L146)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-012/ANL-0038.md -->

##### ANL-0039 [implemented, violated]
The divisor must not be zero.

<!-- predictable:analysis -->

<!-- predictable:subject=F169.mul -->

<!-- predictable:vc=il5.arithmetic -->

<!-- predictable:sibling-vcs=il6.arithmetic -->

- **Code locations:** [src/ring.rs:140-146](../src/ring.rs#L140-L146)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-012/ANL-0039.md -->

#### Z13Eta.add <!-- predictable:group -->

##### ANL-0040 [implemented, violated]
`Z13Eta.add` only works when 0 is at most 0 and 0 is less than the `length` of the `0` of the `Z13Eta`.

<!-- predictable:analysis -->

<!-- predictable:subject=Z13Eta.add -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/ring.rs:81-87](../src/ring.rs#L81-L87)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-012/ANL-0040.md -->

#### Z13Eta.inv <!-- predictable:group -->

##### ANL-0041 [implemented, violated]
`Z13Eta.inv` only works when 0 is at most 0 and 0 is less than the `length` of the `0` of the `Z13Eta`.

<!-- predictable:analysis -->

<!-- predictable:subject=Z13Eta.inv -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/ring.rs:27-29](../src/ring.rs#L27-L29)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-012/ANL-0041.md -->

#### Z13Eta.mul <!-- predictable:group -->

##### ANL-0042 [implemented, violated]
`Z13Eta.mul` only works when 0 is at most 0 and 0 is less than the `length` of the `0` of the `Z13Eta`.

<!-- predictable:analysis -->

<!-- predictable:subject=Z13Eta.mul -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/ring.rs:105-120](../src/ring.rs#L105-L120)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-012/ANL-0042.md -->

##### ANL-0043 [implemented, violated]
The divisor must not be zero.

<!-- predictable:analysis -->

<!-- predictable:subject=Z13Eta.mul -->

<!-- predictable:vc=il7.arithmetic -->

<!-- predictable:sibling-vcs=il8.arithmetic il9.arithmetic -->

- **Code locations:** [src/ring.rs:105-120](../src/ring.rs#L105-L120)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-012/ANL-0043.md -->

#### Z13Eta.neg <!-- predictable:group -->

##### ANL-0044 [implemented, violated]
`Z13Eta.neg` only works when 0 is at most 0 and 0 is less than the `length` of the `0` of the `Z13Eta`.

<!-- predictable:analysis -->

<!-- predictable:subject=Z13Eta.neg -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/ring.rs:126-132](../src/ring.rs#L126-L132)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-012/ANL-0044.md -->

#### Z13Eta.norm <!-- predictable:group -->

##### ANL-0045 [implemented, violated]
`Z13Eta.norm` only works when 0 is at most 0 and 0 is less than the `length` of the `0` of the `Z13Eta`.

<!-- predictable:analysis -->

<!-- predictable:subject=Z13Eta.norm -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/ring.rs:51-62](../src/ring.rs#L51-L62)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-012/ANL-0045.md -->

##### ANL-0046 [implemented, violated]
The divisor must not be zero.

<!-- predictable:analysis -->

<!-- predictable:subject=Z13Eta.norm -->

<!-- predictable:vc=il19.arithmetic -->

<!-- predictable:sibling-vcs=il20.arithmetic -->

- **Code locations:** [src/ring.rs:51-62](../src/ring.rs#L51-L62)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-012/ANL-0046.md -->

##### ANL-0047 [implemented, verified]
`Z13Eta.norm` only works when 0 is at most 0 and 0 is less than the `length` of `r0`.

<!-- predictable:analysis -->

<!-- predictable:subject=Z13Eta.norm -->

<!-- predictable:vc=il4.bounds -->

- **Code locations:** [src/ring.rs:51-62](../src/ring.rs#L51-L62)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-012/ANL-0047.md -->

#### Z13Eta.phi1 <!-- predictable:group -->

##### ANL-0048 [implemented, violated]
`Z13Eta.phi1` only works when 0 is at most 0 and 0 is less than the `length` of the `0` of the `Z13Eta`.

<!-- predictable:analysis -->

<!-- predictable:subject=Z13Eta.phi1 -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/ring.rs:65-67](../src/ring.rs#L65-L67)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-012/ANL-0048.md -->

#### Z13Eta.phi2 <!-- predictable:group -->

##### ANL-0049 [implemented, violated]
`Z13Eta.phi2` only works when 0 is at most 0 and 0 is less than the `length` of the `0` of the `Z13Eta`.

<!-- predictable:analysis -->

<!-- predictable:subject=Z13Eta.phi2 -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/ring.rs:70-75](../src/ring.rs#L70-L75)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-012/ANL-0049.md -->

#### Z13Eta.smul <!-- predictable:group -->

##### ANL-0050 [implemented, violated]
`Z13Eta.smul` only works when 0 is at most 0 and 0 is less than the `length` of the `0` of the `Z13Eta`.

<!-- predictable:analysis -->

<!-- predictable:subject=Z13Eta.smul -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/ring.rs:33-40](../src/ring.rs#L33-L40)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-012/ANL-0050.md -->

#### Z13Eta.sub <!-- predictable:group -->

##### ANL-0051 [implemented, violated]
`Z13Eta.sub` only works when 0 is at most 0 and 0 is less than the `length` of the `0` of the `Z13Eta`.

<!-- predictable:analysis -->

<!-- predictable:subject=Z13Eta.sub -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/ring.rs:93-99](../src/ring.rs#L93-L99)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-012/ANL-0051.md -->

#### Z13Eta.trace <!-- predictable:group -->

##### ANL-0052 [implemented, violated]
`Z13Eta.trace` only works when 0 is at most 0 and 0 is less than the `length` of the `0` of the `Z13Eta`.

<!-- predictable:analysis -->

<!-- predictable:subject=Z13Eta.trace -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/ring.rs:45-47](../src/ring.rs#L45-L47)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-012/ANL-0052.md -->
