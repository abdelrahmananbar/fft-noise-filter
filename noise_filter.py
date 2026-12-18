"""Remove tonal noise from a synthesized song using the FFT.

The program builds a short two-hand piano phrase from sine waves, adds two
noise tones at random frequencies, then finds each noise tone as the tallest
peak in the spectrum and subtracts it. It shows the three signals in the time
and frequency domains and can play them, save the plots, or save WAV files.

Run ``python noise_filter.py --help`` for the options.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DURATION = 3.0          # seconds
SAMPLES = 12 * 1024     # 12,288 samples over 3 s, about 4,096 Hz
MAX_NOISE_HZ = 512      # noise tones are drawn from 0-511 Hz

# Left hand plays the melody (E3, F3, G3, D3, C3), right hand holds middle C.
LEFT_HAND = np.array([164.81, 174.61, 196.00, 164.81, 196.00, 146.83, 130.81, 146.83, 164.81, 146.83])
RIGHT_HAND = np.full(LEFT_HAND.shape, 261.63)
NOTE_START = np.array([0.0, 0.3, 0.5, 0.8, 1.0, 1.2, 1.4, 1.8, 2.0, 2.3])   # seconds
NOTE_LENGTH = np.array([0.2, 0.1, 0.2, 0.1, 0.1, 0.1, 0.2, 0.1, 0.2, 0.1])  # seconds


@dataclass
class Result:
    t: np.ndarray            # time axis (s)
    song: np.ndarray         # clean signal
    noisy: np.ndarray        # song + noise
    filtered: np.ndarray     # noisy with the detected tones removed
    noise_hz: list[int]      # frequencies that were added
    removed_hz: list[float]  # frequencies the filter found and removed


def time_axis() -> np.ndarray:
    return np.linspace(0, DURATION, SAMPLES)


def sample_rate(t: np.ndarray) -> float:
    return 1.0 / (t[1] - t[0])


def synthesize_song(t: np.ndarray) -> np.ndarray:
    """Each note is the sum of both hands' tones, switched on for its length."""
    song = np.zeros_like(t)
    for left, right, start, length in zip(LEFT_HAND, RIGHT_HAND, NOTE_START, NOTE_LENGTH):
        tone = np.sin(2 * np.pi * left * t) + np.sin(2 * np.pi * right * t)
        gate = (t >= start) & (t <= start + length)
        song += tone * gate
    return song


def noise_tones(t: np.ndarray, frequencies: list[int]) -> np.ndarray:
    """Unit-amplitude sine tones lasting the whole clip."""
    return sum(np.sin(2 * np.pi * f * t) for f in frequencies)


def spectrum(x: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Single-sided amplitude spectrum, limited to 0-512 Hz."""
    freqs = np.fft.rfftfreq(len(x), d=t[1] - t[0])
    amplitude = 2 / len(x) * np.abs(np.fft.rfft(x))
    keep = freqs < MAX_NOISE_HZ
    return freqs[keep], amplitude[keep]


def remove_tones(noisy: np.ndarray, t: np.ndarray, count: int = 2) -> tuple[np.ndarray, list[float]]:
    """Remove the ``count`` strongest tones, one at a time.

    The noise tones last the whole clip while each note lasts a fraction of a
    second, so each noise tone is the tallest peak in the spectrum. The peak's
    frequency is rounded to a whole hertz and a unit sine at that frequency is
    subtracted, which cancels the tone exactly because that is how it was made.
    """
    signal = noisy.copy()
    removed = []
    for _ in range(count):
        freqs, amplitude = spectrum(signal, t)
        peak = float(np.round(freqs[np.argmax(amplitude)]))
        signal = signal - np.sin(2 * np.pi * peak * t)
        removed.append(peak)
    return signal, removed


def run(seed: int | None = None) -> Result:
    rng = np.random.default_rng(seed)
    t = time_axis()
    song = synthesize_song(t)
    noise_hz = [int(f) for f in rng.integers(1, MAX_NOISE_HZ, size=2)]
    noisy = song + noise_tones(t, noise_hz)
    filtered, removed = remove_tones(noisy, t, count=len(noise_hz))
    return Result(t, song, noisy, filtered, noise_hz, removed)


def plot(result: Result, out_dir: Path | None) -> None:
    import matplotlib.pyplot as plt

    rows = [("Song", result.song), ("Song with noise", result.noisy), ("Filtered song", result.filtered)]

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    for ax, (title, x) in zip(axes, rows):
        ax.plot(result.t, x, linewidth=0.6, color="#1f5f8b")
        ax.set_title(title, loc="left")
        ax.set_ylabel("Amplitude")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Time domain")
    if out_dir:
        fig.savefig(out_dir / "time-domain.png", dpi=150)

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    for ax, (title, x) in zip(axes, rows):
        freqs, amplitude = spectrum(x, result.t)
        ax.plot(freqs, amplitude, linewidth=0.8, color="#1f5f8b")
        ax.set_title(title, loc="left")
        ax.set_ylabel("Amplitude")
    for f in result.noise_hz:
        right = f > 0.8 * MAX_NOISE_HZ
        axes[1].annotate(f"{f} Hz noise", xy=(f, 1.0), xytext=(f - 8 if right else f + 8, 0.85),
                         ha="right" if right else "left", fontsize=9, color="#b3261e")
    axes[-1].set_xlabel("Frequency (Hz)")
    fig.suptitle("Frequency domain")
    if out_dir:
        fig.savefig(out_dir / "frequency-domain.png", dpi=150)


def save_audio(result: Result, out_dir: Path) -> None:
    from scipy.io import wavfile

    rate = int(round(sample_rate(result.t)))
    for name, x in (("song", result.song), ("noisy", result.noisy), ("filtered", result.filtered)):
        pcm = np.int16(np.clip(x / 4, -1, 1) * 32767)   # the noisy signal peaks near 4
        wavfile.write(out_dir / f"{name}.wav", rate, pcm)


def play(result: Result) -> None:
    import sounddevice as sd

    rate = sample_rate(result.t)
    for x in (result.song, result.noisy, result.filtered):
        sd.play(x / 4, rate)
        sd.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, help="seed for the noise frequencies, for a repeatable run")
    parser.add_argument("--save", type=Path, metavar="DIR", help="save the plots and WAV files to DIR")
    parser.add_argument("--no-play", action="store_true", help="do not play the three signals")
    parser.add_argument("--no-show", action="store_true", help="do not open the plot windows")
    args = parser.parse_args()

    result = run(args.seed)
    error = np.max(np.abs(result.filtered - result.song))
    print(f"Noise added at   {', '.join(f'{f} Hz' for f in result.noise_hz)}")
    print(f"Filter removed   {', '.join(f'{f:g} Hz' for f in result.removed_hz)}")
    print(f"Largest difference from the clean song: {error:.2e}")

    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        save_audio(result, args.save)
    plot(result, args.save)
    if not args.no_play:
        play(result)
    if not args.no_show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
