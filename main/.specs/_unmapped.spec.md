---
predictable: spec
---
## Specification Details
- **ID:** SPEC-002
- **Name:** Unmapped

### Description
`Unmapped` — Unmapped. Can fail: “`new'` can fail with the error `Panic`.” 3 stated failures.

### Notation

`implemented` — the operation exists in the code; every machine-written row carries it.

Tags: `[implemented, stated-failure]` — the operation is stated to fail with a named error — a behaviour it has, and one this analysis did not settle as prevented. A row that refuses through a function it calls names it under Enforced by.

**Enforced by** names the function that performs the check, on whatever row carries it: the tag says what the analysis could settle, not whether a check exists. Ids in the machine-managed sections below are assigned per run and are not stable references; cite the requirement's sentence.

### Analysis

#### SpectralAttention.new' <!-- predictable:group -->

##### ANL-0001 [implemented, stated-failure]
Calling `new'` can fail with the error `Panic`.

<!-- predictable:analysis -->

<!-- predictable:subject=SpectralAttention.new' -->

<!-- predictable:vc=il1.self-guard -->

<!-- predictable:throws=Panic -->

#### TatePE.new' <!-- predictable:group -->

##### ANL-0002 [implemented, stated-failure]
Calling `new'` can fail with the error `Panic`.

<!-- predictable:analysis -->

<!-- predictable:subject=TatePE.new' -->

<!-- predictable:vc=il1.self-guard -->

<!-- predictable:throws=Panic -->

#### ZetaModel.new' <!-- predictable:group -->

##### ANL-0003 [implemented, stated-failure]
Calling `new'` can fail with the error `Panic`.

<!-- predictable:analysis -->

<!-- predictable:subject=ZetaModel.new' -->

<!-- predictable:vc=il1.self-guard -->

<!-- predictable:throws=Panic -->

- **Enforced by:** `TatePE's constructor`
