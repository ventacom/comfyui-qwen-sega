from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class QwenSEGASettings:
    sega_strength: float = 1.0
    sega_start_percent: float = 0.0
    sega_end_percent: float = 1.0
    frequency_mode: str = "adaptive"
    low_freq_weight: float = 1.0
    high_freq_weight: float = 1.0
    rope_scale_min: float = 0.9
    rope_scale_max: float = 1.2
    debug: bool = False

    def __post_init__(self):
        if self.sega_start_percent > self.sega_end_percent:
            raise ValueError("sega_start_percent must be <= sega_end_percent")
        if self.rope_scale_min <= 0 or self.rope_scale_max <= 0:
            raise ValueError("rope scales must be positive")
        if self.rope_scale_min > self.rope_scale_max:
            raise ValueError("rope_scale_min must be <= rope_scale_max")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_any(cls, value):
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls(**value)
        raise TypeError(f"Unsupported settings value: {type(value)!r}")
