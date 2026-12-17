rule "zetaModel_train_step_requires_hall_0_self_last_x_is_present_self_error_cache_is_present"
  tier: pure
  effect: pure
  given:
  when: call precondition "hall <= 0 || !(self.last_x is present) || !(self.error_cache is present)"
  then:
    throw "hall <= 0 || !(self.last_x is present) || !(self.error_cache is present)"
  contracts:
    pre: call requires "hall <= 0 || !(self.last_x is present) || !(self.error_cache is present)"
  examples: