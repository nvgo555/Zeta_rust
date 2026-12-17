---
predictable: spec
---
## Specification Details
- **ID:** SPEC-018
- **Name:** main.rs

### Description
`main.rs` — Main. This project's call graph records DIRECT calls only, so a function passed to a container, destructured into an exported binding, or reached through a dynamic lookup is not one it can see. Within that limit it records no call to this module. At least one of its operations is exported. At run time it reaches 5 other parts of the project. No requirements recorded yet — 2 declarations were examined and no obligation was decided about them.
