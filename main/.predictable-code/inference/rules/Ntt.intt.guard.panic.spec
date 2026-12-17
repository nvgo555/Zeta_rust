rule "ntt_intt_guard_panic"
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