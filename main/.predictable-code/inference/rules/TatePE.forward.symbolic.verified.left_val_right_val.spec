rule "tatePE_forward_ensures_left_val_right_val"
  tier: pure
  effect: pure
  given:
  when: call precondition "left_val == right_val"
  then:
  contracts:
    pre: call ensures "left_val == right_val"
  examples: