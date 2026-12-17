rule "zetaModel_new'_ensures_d_2_0"
  tier: pure
  effect: pure
  given:
  when: call precondition "d % 2 == 0"
  then:
  contracts:
    pre: call ensures "d % 2 == 0"
  examples: