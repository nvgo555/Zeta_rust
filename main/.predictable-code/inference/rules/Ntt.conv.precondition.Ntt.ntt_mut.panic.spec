rule "ntt_conv_inherits_Ntt_ntt_mut_panic"
  tier: pure
  effect: pure
  given:
  when: call ntt_mut_would_throw "Panic"
  then:
    throw "Panic"
  examples:
    example "caller hits Ntt.ntt_mut guard":
      inputs:
      expected: error "Panic"