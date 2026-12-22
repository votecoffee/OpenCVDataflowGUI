# WAV spectrogram

**WAV spectrogram** (`input.wav_spectrogram`) appears under **OpenCV → Video I/O
→ Audio**. It reads a recorded PCM WAV with Python's standard library and
uses OpenCV's row-wise DFT to create an image. Open the [pneumatic drill
example](<../examples/OpenCV Python Samples/wav_spectrogram/README.md>) to see
four measured starts in one recording.

## Input and controls

Use 8-, 16-, 24- or 32-bit integer PCM with up to eight channels and a sample
rate up to 192 kHz. Relative paths resolve from the saved project. The input
limit is 64 MiB, 30 seconds and four million sample frames. **Mix** averages
all channels. **First** or **Second** measures one channel directly. Opposite
phases can cancel in a mix.

Choose a Hann, Hamming, Blackman or rectangular window. Set **Window
samples** for the segment length and **Hop samples** for the spacing between
successive starts. Every column represents a complete segment. The last
incomplete window is omitted. Set **FFT size** to zero to use the window
length, or a larger size for zero padding. Zero padding gives a denser
frequency grid with the same window resolution. The transform accepts at
most 4,096 columns and 8,388,608 padded DFT samples.

## Output grid and scale

| Output | Meaning |
| --- | --- |
| **Image** | Colorized preview of the time-frequency grid. Color map and display bounds affect this image. |
| **Decibels** | Float32 one-sided spectral amplitude in dBFS with a floor of −160. |
| **Report** | WAV format, grid calibration, and the peak time, frequency and amplitude within the emitted band. The peak fields are empty when all bins are at the floor. |

On both images, column `x` represents a window center at
`time_at_left_seconds + x * time_step_seconds`. Row `y` represents
`frequency_at_top_hz - y * frequency_step_hz`. The frequency limit is rounded
down to an FFT bin and capped at the highest available bin. A value of zero
keeps the entire one-sided spectrum, including DC.

The DFT magnitude is divided by the sum of the window weights. Interior
one-sided bins are doubled. DC and the Nyquist bin of an even-size FFT keep
their original scaling. A full-scale, bin-centered sine is approximately
0 dBFS. The scale measures amplitude relative to digital full scale. Acoustic
sound pressure requires a separate microphone calibration.
