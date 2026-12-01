import numpy as np

from ahead import SAMPLE_RATE, pcm_bytes


FRAME_LENGTH = 400
FRAME_STEP = 160
FFT_LENGTH = 512
MEL_BINS = 32
FREQUENCY_MIN = 60.0
FREQUENCY_MAX = 8000.0
FLOOR_DB = -80.0
FRAME_COUNT = 1 + (SAMPLE_RATE - FRAME_LENGTH) // FRAME_STEP
INPUT_SHAPE = (FRAME_COUNT, MEL_BINS, 1)


def mel_filterbank():
    mel_bounds = 2595 * np.log10(1 + np.array([FREQUENCY_MIN, FREQUENCY_MAX]) / 700)
    mel_edges = np.linspace(*mel_bounds, MEL_BINS + 2)
    edges_hz = 700 * (10 ** (mel_edges / 2595) - 1)
    bins = np.fft.rfftfreq(FFT_LENGTH, 1 / SAMPLE_RATE)[:, None]
    rising = (bins - edges_hz[:-2]) / (edges_hz[1:-1] - edges_hz[:-2])
    falling = (edges_hz[2:] - bins) / (edges_hz[2:] - edges_hz[1:-1])
    return np.maximum(0, np.minimum(rising, falling)).astype(np.float32)


WINDOW = np.hanning(FRAME_LENGTH).astype(np.float32)
WINDOW_GAIN = WINDOW.sum() ** 2
FILTERBANK = mel_filterbank()


def logmel(samples, gain_db=0.0):
    frames = np.lib.stride_tricks.sliding_window_view(samples, FRAME_LENGTH, axis=-1)
    spectrum = np.fft.rfft(frames[..., ::FRAME_STEP, :] * WINDOW, FFT_LENGTH)
    power = (np.abs(spectrum) ** 2 / WINDOW_GAIN).astype(np.float32)
    mel_power = power @ FILTERBANK
    db = 10 * np.log10(np.maximum(mel_power, 1e-12)) + gain_db
    return (np.clip(db, FLOOR_DB, 0) / -FLOOR_DB + 1)[..., None].astype(np.float32)


def load_split(root, records, seconds, rng=None):
    values = np.empty((len(records), len(seconds), *INPUT_SHAPE), dtype=np.float32)
    labels = np.empty(len(records), dtype=np.int64)
    for index, (name, label) in enumerate(records):
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Falta {path}; execute ml/ahead.py com o mesmo --data, --limit e --seed")
        pcm = np.frombuffer(pcm_bytes(str(path)), dtype="<i2")
        windows = pcm.reshape(-1, SAMPLE_RATE)[seconds].astype(np.float32) / 32768
        # A nonzero shift changes log-mel energy without resampling the audio.
        gain_db = rng.uniform(-6, 6, (len(seconds), 1, 1)) if rng is not None else 0.0
        values[index] = logmel(windows, gain_db)
        labels[index] = label
    return values, labels
