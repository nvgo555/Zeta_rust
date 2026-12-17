rule "tatePE_forward_guard_panic"
  tier: pure
  effect: pure
  given:
  when: left_val != right_val
  then:
    throw "Panic"
  examples:
    example "guard trips":
      inputs:
      expected: error "Panic"