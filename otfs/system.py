"""ZP-OTFS transmitter, channel and receiver (rectangular pulses), batched over B frames."""
import numpy as np
from .config import M, N, MN, L, MD, LP, KP, KP2, QAM
from .channel import channel_matrix


def make_frames(B, rng, xp, layout="embedded"):
    """Delay-Doppler grid. Returns the frame X (B, M, N) and the data symbol indices.

    layout = "embedded"     : Fig. 2 of the paper. 4-QAM data in rows 0..MD-1, one pilot at (LP, KP),
                              all other guard cells 0.
             "two_pilots"   : as "embedded", with a second pilot of the same power at (LP, KP2).
             "superimposed" : data-aided setup of [16]. 4-QAM data on every cell, no guard cells,
                              pilot added on top of the data at (LP, KP).
    """
    rows = M if layout == "superimposed" else MD
    idx = rng.integers(0, 4, (B, rows, N))     # random symbol indices
    X = np.zeros((B, M, N), complex)
    X[:, :rows, :] = QAM[idx]                  # data
    X[:, LP, KP] += xp                         # pilot
    if layout == "two_pilots":
        X[:, LP, KP2] += xp                    # second pilot
    return X, idx


def dd_to_time(X):
    """Delay-Doppler grid -> transmitted time samples s[m + nM]."""
    xt = np.fft.ifft(X, axis=2) * np.sqrt(N)                  # N-point IFFT per delay row
    return xt.transpose(0, 2, 1).reshape(X.shape[0], MN)      # read out column by column


def apply_channel(s, g, sigma2, rng):
    """r[q] = sum_l g[l, q] s[q - l] + noise (paper eq. 5)."""
    r = np.zeros_like(s)
    for tap in range(L):
        shifted = np.zeros_like(s)
        shifted[:, tap:] = s[:, :MN - tap]                    # delay by `tap` samples
        r += g[:, tap, :] * shifted                           # time-varying tap gain
    noise = (rng.standard_normal(r.shape) + 1j * rng.standard_normal(r.shape)) * np.sqrt(sigma2 / 2)
    return r + noise


def time_to_dt(r):
    """Received time samples -> delay-time grid (B, M, N)."""
    return r.reshape(r.shape[0], N, M).transpose(0, 2, 1)


def dt_to_dd(Yt):
    """Delay-time grid -> delay-Doppler grid (N-point FFT per delay row)."""
    return np.fft.fft(Yt, axis=2) / np.sqrt(N)


def simulate(B, rng, ch, snr_db, ep_es_db, layout="embedded"):
    """Full link for B frames: build frames, pass through channel, receive."""
    sigma2 = 10 ** (-snr_db / 10)              # noise power (data symbol energy = 1)
    xp = np.sqrt(10 ** (ep_es_db / 10))        # pilot amplitude from Ep/Es
    X, idx = make_frames(B, rng, xp, layout)
    g = channel_matrix(ch["h"], ch["k"], ch["l"])
    r = apply_channel(dd_to_time(X), g, sigma2, rng)
    Yt = time_to_dt(r)
    return dict(Y=dt_to_dd(Yt), Yt=Yt, X=X, idx=idx, g=g, xp=xp, sigma2=sigma2)
