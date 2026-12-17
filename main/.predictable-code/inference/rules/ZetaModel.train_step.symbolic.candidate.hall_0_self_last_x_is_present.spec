rule "zetaModel_train_step_requires_hall_0_self_last_x_is_present"
  tier: pure
  effect: pure
  given:
  when: call precondition "hall <= 0 || !(self.last_x is present)"
  then:
    throw "hall <= 0 || !(self.last_x is present)"
  contracts:
    pre: call requires "hall <= 0 || !(self.last_x is present)"
  examples: