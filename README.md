# FFT noise filter

A short piano phrase is synthesized from sine waves, two noise tones at random frequencies are added on top, and the noise is then removed by finding it in the frequency spectrum. The result is the original song again, to within floating‑point error.

![Spectrum of the song, the noisy song and the filtered song](docs/frequency-domain.png)

## How it works

1. **Synthesize the song.** Each of 10 notes is a left‑hand melody tone (E3, F3, G3, D3 or C3) plus a right‑hand middle C (261.63 Hz). Each note is switched on for 0.1 s or 0.2 s within a 3‑second clip sampled at about 4,096 Hz.
2. **Add noise.** Two sine tones at random whole‑number frequencies between 1 and 511 Hz are added, both running for the whole clip.
3. **Find the noise.** The notes are short, so their energy spreads across neighboring frequencies. The noise tones last the whole clip, so each shows up as the tallest, narrowest peak in the FFT magnitude spectrum.
4. **Remove it.** The tallest peak's frequency is rounded to the nearest hertz, and a sine at that frequency is subtracted. Then the spectrum is computed again and the next tallest peak is removed.

Subtracting the tone cancels it exactly, because the noise is known to be a unit‑amplitude sine with zero phase. Noise of unknown amplitude or phase would need both estimated from the FFT bin, or a notch filter.

| Signal | Time domain |
|---|---|
| Song, song with noise, filtered song | ![Time domain of the three signals](docs/time-domain.png) |

Listen to the three versions: [song](docs/song.wav), [with noise](docs/noisy.wav), [filtered](docs/filtered.wav). These are the run with `--seed 7`, which adds noise at 483 Hz and 320 Hz.

## Run it

```bash
pip install -r requirements.txt
python noise_filter.py
```

The program prints the noise frequencies it added and the ones it removed, plays the three signals, and opens the plots.

| Option | Effect |
|---|---|
| `--seed N` | Use the same noise frequencies on every run |
| `--save DIR` | Save the plots as PNG and the three signals as WAV files |
| `--no-play` | Don't play audio (`sounddevice` is then not needed) |
| `--no-show` | Don't open plot windows |

```
$ python noise_filter.py --seed 7 --no-play --no-show
Noise added at   483 Hz, 320 Hz
Filter removed   320 Hz, 483 Hz
Largest difference from the clean song: 6.66e-16
```

## Tests

```bash
pip install pytest
pytest
```

The tests run the filter with 25 different seeds and check two things each time: it removes exactly the frequencies that were added, and the result matches the clean song. They also check the note timing, the spectrum of a pure tone and the sample rate. GitHub Actions runs them on every push.

## Files

```
noise_filter.py            synthesis, noise, spectrum, filter, plots, audio
tests/test_noise_filter.py tests
docs/                      plots and WAV files from the --seed 7 run
```

Built with Python, NumPy (FFT), Matplotlib and sounddevice.
