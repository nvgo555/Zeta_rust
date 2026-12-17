rule "spectralAttention_new'_ensures_d_6_0"
  tier: pure
  effect: pure
  given:
  when: call precondition "d % 6 == 0"
  then:
  contracts:
    pre: call ensures "d % 6 == 0"
  examples: