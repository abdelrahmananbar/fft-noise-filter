import numpy as np
import pytest

import noise_filter as nf


@pytest.mark.parametrize("seed", range(25))
def test_filter_finds_the_noise_and_recovers_the_song(seed):
    result = nf.run(seed)
    assert sorted(result.removed_hz) == sorted(result.noise_hz)
    assert np.max(np.abs(result.filtered - result.song)) < 1e-9


def test_song_is_silent_between_notes():
    t = nf.time_axis()
    song = nf.synthesize_song(t)
    assert np.all(song[(t > 0.21) & (t < 0.29)] == 0)
    assert np.all(song[t > 2.41] == 0)


def test_spectrum_peaks_at_a_pure_tone():
    t = nf.time_axis()
    freqs, amplitude = nf.spectrum(np.sin(2 * np.pi * 200 * t), t)
    assert freqs[np.argmax(amplitude)] == pytest.approx(200, abs=0.5)
    assert amplitude.max() == pytest.approx(1, abs=0.05)


def test_sample_rate_is_about_4096_hz():
    assert nf.sample_rate(nf.time_axis()) == pytest.approx(4096, rel=1e-3)
