"""
Signal-processing filters for smooth cursor and bounding-box tracking.

Included:
  - LowPassFilter      : first-order IIR
  - OneEuroFilter      : adaptive jitter-reduction (Casiez et al. 2012)
  - OneEuroFilter2D    : 2-D wrapper for cursor (x, y)
  - EMAFilter          : exponential moving average (scalar)
  - EMAFilter2D        : 2-D EMA
  - KalmanFilter1D     : simple 1-D Kalman filter
  - BBoxKalmanFilter   : 4-channel Kalman for (x, y, w, h)
"""

from __future__ import annotations
import math
from typing import Optional, Tuple


# ─────────────────────────────── Low-pass ────────────────────────────────────

class LowPassFilter:
    """First-order IIR (exponential smoothing)."""

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self._x: Optional[float] = None

    def filter(self, x: float, alpha: Optional[float] = None) -> float:
        a = alpha if alpha is not None else self.alpha
        if self._x is None:
            self._x = x
        else:
            self._x = a * x + (1.0 - a) * self._x
        return self._x

    def last(self) -> Optional[float]:
        return self._x

    def reset(self) -> None:
        self._x = None


# ─────────────────────────── One Euro Filter ─────────────────────────────────

class OneEuroFilter:
    """
    One Euro Filter — adaptive low-pass filter.

    At low velocities the cutoff is low (heavy smoothing, removes jitter).
    At high velocities the cutoff rises (light smoothing, stays responsive).

    Reference: Casiez, Roussel & Vogel (CHI 2012).

    Parameters
    ----------
    freq        : nominal sampling frequency (Hz)
    min_cutoff  : minimum cutoff frequency — controls jitter at rest
    beta        : speed coefficient — how fast cutoff rises with speed
    d_cutoff    : cutoff for the derivative signal
    """

    def __init__(self, freq: float = 60.0, min_cutoff: float = 1.0,
                 beta: float = 0.007, d_cutoff: float = 1.0):
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_f = LowPassFilter()
        self._dx_f = LowPassFilter()
        self._last_ts: Optional[float] = None

    # ------------------------------------------------------------------

    def _alpha(self, cutoff: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        te = 1.0 / self.freq
        return 1.0 / (1.0 + tau / te)

    def filter(self, x: float, timestamp: Optional[float] = None) -> float:
        # Update freq from real timestamps when available
        if timestamp is not None:
            if self._last_ts is not None:
                dt = timestamp - self._last_ts
                if dt > 0:
                    self.freq = 1.0 / dt
            self._last_ts = timestamp

        prev = self._x_f.last()
        dx = 0.0 if prev is None else (x - prev) * self.freq
        edx = self._dx_f.filter(dx, self._alpha(self.d_cutoff))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self._x_f.filter(x, self._alpha(cutoff))

    def reset(self) -> None:
        self._x_f.reset()
        self._dx_f.reset()
        self._last_ts = None


class OneEuroFilter2D:
    """2-D One Euro Filter (x, y)."""

    def __init__(self, freq: float = 60.0, min_cutoff: float = 1.0,
                 beta: float = 0.007, d_cutoff: float = 1.0):
        kw = dict(freq=freq, min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self.fx = OneEuroFilter(**kw)
        self.fy = OneEuroFilter(**kw)

    def filter(self, x: float, y: float,
               timestamp: Optional[float] = None) -> Tuple[float, float]:
        return self.fx.filter(x, timestamp), self.fy.filter(y, timestamp)

    def reset(self) -> None:
        self.fx.reset()
        self.fy.reset()

    def update_params(self, min_cutoff: float, beta: float) -> None:
        for f in (self.fx, self.fy):
            f.min_cutoff = min_cutoff
            f.beta = beta


# ──────────────────────────── EMA Filters ────────────────────────────────────

class EMAFilter:
    """Exponential Moving Average (scalar)."""

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self._v: Optional[float] = None

    def update(self, x: float) -> float:
        if self._v is None:
            self._v = x
        else:
            self._v = self.alpha * x + (1.0 - self.alpha) * self._v
        return self._v

    def reset(self) -> None:
        self._v = None

    @property
    def value(self) -> Optional[float]:
        return self._v


class EMAFilter2D:
    """2-D EMA for bounding-box centre or cursor pre-filter."""

    def __init__(self, alpha: float = 0.5):
        self.fx = EMAFilter(alpha)
        self.fy = EMAFilter(alpha)

    def update(self, x: float, y: float) -> Tuple[float, float]:
        return self.fx.update(x), self.fy.update(y)

    def reset(self) -> None:
        self.fx.reset()
        self.fy.reset()

    def set_alpha(self, alpha: float) -> None:
        self.fx.alpha = alpha
        self.fy.alpha = alpha


# ──────────────────────────── Kalman Filters ─────────────────────────────────

class KalmanFilter1D:
    """
    Minimal constant-velocity Kalman filter (scalar).
    Great for smoothing bbox coordinates without lag.
    """

    def __init__(self, process_noise: float = 1e-3,
                 measurement_noise: float = 0.05):
        self.Q = process_noise
        self.R = measurement_noise
        self._x: Optional[float] = None
        self._P = 1.0

    def update(self, z: float) -> float:
        if self._x is None:
            self._x = z
            return z
        P_pred = self._P + self.Q
        K = P_pred / (P_pred + self.R)
        self._x = self._x + K * (z - self._x)
        self._P = (1.0 - K) * P_pred
        return self._x

    def reset(self) -> None:
        self._x = None
        self._P = 1.0


class BBoxKalmanFilter:
    """Independent Kalman filter on each of (x, y, w, h)."""

    def __init__(self, process_noise: float = 5e-4,
                 measurement_noise: float = 0.05):
        self._filters = [
            KalmanFilter1D(process_noise, measurement_noise) for _ in range(4)
        ]

    def update(self, x: float, y: float,
               w: float, h: float) -> Tuple[float, float, float, float]:
        vals = (x, y, w, h)
        return tuple(f.update(v) for f, v in zip(self._filters, vals))  # type: ignore

    def reset(self) -> None:
        for f in self._filters:
            f.reset()
