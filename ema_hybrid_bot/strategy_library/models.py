"""Common, execution-free strategy signal models."""
from dataclasses import asdict, dataclass
from typing import Optional

@dataclass(frozen=True)
class StrategySignal:
    strategy_id: str
    symbol: str
    timeframe: str
    direction: str
    confidence: float
    timestamp: str
    price: float
    reason: str
    data_quality: str = "VALID"
    reference_level: Optional[float] = None
    def to_dict(self):
        return asdict(self)
