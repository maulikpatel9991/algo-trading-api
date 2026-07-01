def risk_management(price):
    stop_loss = price * 0.95
    target = price * 1.10
    return stop_loss, target