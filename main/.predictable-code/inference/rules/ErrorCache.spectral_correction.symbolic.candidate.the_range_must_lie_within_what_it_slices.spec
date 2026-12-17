rule "errorCache_spectral_correction_requires_the_range_must_lie_within_what_it_slices"
  tier: pure
  effect: pure
  given:
  when: call precondition "The range must lie within what it slices."
  then:
    throw "The range must lie within what it slices."
  contracts:
    pre: call requires "The range must lie within what it slices."
  examples: