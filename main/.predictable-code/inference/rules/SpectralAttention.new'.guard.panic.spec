rule "spectralAttention_new'_guard_panic"
  tier: pure
  effect: pure
  given:
  when: true
  then:
    throw "Panic"
  examples:
    example "guard trips":
      inputs:
      expected: error "Panic"