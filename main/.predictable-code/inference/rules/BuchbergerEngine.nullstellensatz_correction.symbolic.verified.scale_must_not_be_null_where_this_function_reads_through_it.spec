rule "buchbergerEngine_nullstellensatz_correction_ensures_scale_must_not_be_null_where_this_function_reads_through_it"
  tier: pure
  effect: pure
  given:
  when: call precondition "`scale` must not be null where this function reads through it."
  then:
  contracts:
    pre: call ensures "`scale` must not be null where this function reads through it."
  examples: