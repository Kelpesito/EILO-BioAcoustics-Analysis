"""
ema.py

Exponential Moving Average (EMA) of a monitored metric
"""


class EMA:
    """
    An Exponential Moving Average implementation to smooth a noisy metric along the epochs.

    Two initialization schemes are available:

    - bias_correction=True (default): the accumulator starts at 0 and is renormalized so
      that the weights of the observed values sum to 1:
          m_0 = 0
          m_t = alpha * x_t + (1 - alpha) * m_{t-1}
          ema_t = m_t / (1 - (1 - alpha)^t)

    - bias_correction=False: the EMA is initialized with the first raw value:
          ema_1 = x_1
          ema_t = alpha * x_t + (1 - alpha) * ema_{t-1}

    where x_t is the raw metric value at epoch t. Both schemes give ema_1 = x_1 and weights
    summing to 1, and converge as t grows. Without bias correction, x_1 keeps the excess weight
    (1 - alpha)^{t-1} and the EMA lags behind a rising metric in the first epochs; the
    bias-corrected scheme distributes that weight over all the observed values (an effective
    smoothing factor alpha / (1 - (1 - alpha)^t), decreasing from 1 to alpha). Higher alpha values
    follow the raw metric more closely; lower alpha values smooth it more.

    Parameters
    ----------
    alpha: float
        Smoothing factor, in (0, 1]
    bias_correction: bool, optional
        Whether to use the bias-corrected scheme (default = True)
    """
    def __init__(self, alpha: float, bias_correction: bool = True):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1].")

        self.alpha = alpha
        self.bias_correction = bias_correction
        self.t = 0
        self._acc = 0.0
        self.value = None

    def step(self, x: float) -> float:
        """
        Updates the EMA with a new raw value.

        Parameters
        ----------
        x: float
            Raw metric value at the current epoch

        Returns
        -------
        float
            Updated smoothed value
        """
        self.t += 1

        if self.bias_correction:
            self._acc = self.alpha * x + (1 - self.alpha) * self._acc
            self.value = self._acc / (1 - (1 - self.alpha) ** self.t)
        elif self.value is None:
            self.value = x
        else:
            self.value = self.alpha * x + (1 - self.alpha) * self.value

        return self.value
