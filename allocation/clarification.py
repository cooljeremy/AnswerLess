def expected_value(model):
    known = model.allocate((1.,), "focus").utility
    return (1 - model.rho) * model.turn_discount * known - model.tau
