rule "ntt_conv_inherits_Ntt_intt_panic"
  tier: pure
  effect: pure
  given:
  when: call intt_would_throw "Panic"
  then:
    throw "Panic"
  examples:
    example "caller hits Ntt.intt guard":
      inputs:
      expected: error "Panic"