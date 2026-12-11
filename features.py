import numpy as np
BANDS = {'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30), 'gamma': (30, 45)}

def extract(x, fs=256):
    x = np.asarray(x, float)
    f = {'mean': x.mean(), 'std': x.std(), 'variance': x.var(), 'min': x.min(),
         'max': x.max(), 'rms': float(np.sqrt(np.mean(x ** 2)))}
    p = np.abs(np.fft.rfft(x - x.mean())) ** 2 / len(x)
    fr = np.fft.rfftfreq(len(x), 1 / fs)
    m = (fr >= 0.5) & (fr <= 45)
    tot = p[m].sum() + 1e-12
    for k, (a, b) in BANDS.items():
        f[k + '_power'] = p[(fr >= a) & (fr < b)].sum() / tot
    f['dominant_freq'] = fr[m][p[m].argmax()]
    q = p[m] / tot
    f['spectral_entropy'] = float(-(q * np.log2(q + 1e-12)).sum())
    return {k: float(v) for k, v in f.items()}

def synth_signal(label, seed, fs=256, sec=4):
    """Simulated EEG for DEMO mode only (not real patient data)."""
    rng = np.random.default_rng(seed)
    t = np.arange(fs * sec) / fs
    x = rng.normal(0, 10, t.size) + 15 * np.sin(2 * np.pi * rng.uniform(9, 11) * t)
    burst = (not label) and rng.random() < 0.12  # artifact-like bursts make demo harder
    if label or burst:
        f0 = rng.uniform(3, 6)
        x = x * 0.6 + rng.uniform(4, 40) * np.sign(np.sin(2 * np.pi * f0 * t)) * np.exp(-((t * f0) % 1) * 3)
    return x
