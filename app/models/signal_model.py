from pydantic import BaseModel

class Signal(BaseModel):
    symbol: str
    signal: str
    price: float
    stop_loss: float
    target: float
    market_type: str