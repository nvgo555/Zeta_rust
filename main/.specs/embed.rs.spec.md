---
predictable: spec
---
## Specification Details
- **ID:** SPEC-007
- **Name:** embed.rs

### Description
`embed.rs` — Embed. `ZRingEmbed` carries `w`; `TatePE` carries `d`. REFUTED: “`TatePE.forward` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.” “`ZRingEmbed.forward` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.” “`ZRingEmbed.forward` only works when `v` is not equal to 0.” 5 requirements: 4 violated, 1 verified.

### Notation

A requirement is a condition an operation needs in order not to fail in the way its own row names — an operation with several failures carries a row for each, and meeting one says nothing about the others. Some a caller supplies, others the operation establishes and checks itself. Nobody has checked the callers.

`implemented` — the operation exists in the code; every machine-written row carries it.

Tags: `[implemented, verified]` — the operation checks this and refuses when it fails.
`[implemented, violated]` — the analysis found a case where the condition fails. Ids in the machine-managed sections below are assigned per run and are not stable references; cite the requirement's sentence.

### Analysis

#### TatePE.forward <!-- predictable:group -->

##### ANL-0012 [implemented, violated]
`TatePE.forward` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.

<!-- predictable:analysis -->

<!-- predictable:subject=TatePE.forward -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/embed.rs:48-64](../src/embed.rs#L48-L64)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-007/ANL-0012.md -->

##### ANL-0013 [implemented, verified]
`forward` throws `Panic` unless `left_val` is equal to `right_val` — one of 7 conditions under which `forward` fails, and 5 of them are stated here.

<!-- predictable:analysis -->

<!-- predictable:subject=TatePE.forward -->

<!-- predictable:vc=il4.domain-guard -->

<!-- predictable:throws=Panic -->

<!-- predictable:canonical=`TatePE.forward` only works when `left_val` is equal to `right_val`. -->

- **Code locations:** [src/embed.rs:48-64](../src/embed.rs#L48-L64)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-007/ANL-0013.md -->

##### ANL-0014 [implemented, violated]
The divisor must not be zero.

<!-- predictable:analysis -->

<!-- predictable:subject=TatePE.forward -->

<!-- predictable:vc=il5.arithmetic -->

- **Code locations:** [src/embed.rs:48-64](../src/embed.rs#L48-L64)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-007/ANL-0014.md -->

#### ZRingEmbed.forward <!-- predictable:group -->

##### ANL-0015 [implemented, violated]
`ZRingEmbed.forward` only works when 0 is at most 0 and 0 is less than the `length` of `shape`.

<!-- predictable:analysis -->

<!-- predictable:subject=ZRingEmbed.forward -->

<!-- predictable:vc=il1.bounds -->

- **Code locations:** [src/embed.rs:20-35](../src/embed.rs#L20-L35)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-007/ANL-0015.md -->

##### ANL-0016 [implemented, violated]
`ZRingEmbed.forward` only works when `v` is not equal to 0.

<!-- predictable:analysis -->

<!-- predictable:subject=ZRingEmbed.forward -->

<!-- predictable:vc=il5.arithmetic -->

- **Code locations:** [src/embed.rs:20-35](../src/embed.rs#L20-L35)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-007/ANL-0016.md -->
