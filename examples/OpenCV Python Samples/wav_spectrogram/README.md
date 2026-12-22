# Read a pneumatic drill spectrogram

Open [project.json](project.json) and run once. Double-click the filmstrip
image to see four drill starts in the recording. The starts appear at roughly
0, 3, 6 and 9 seconds. The spectrogram has 700 time columns and 257 frequency
rows covering 0–4 kHz.

**Report** gives the calibration for this image. Time increases left to
right in 16 ms steps from the center of the first window at about 32 ms.
Frequency decreases from 4,000 Hz at the top by 15.625 Hz per row.
**Read the bin** samples column 398, row 241. On the saved recording this
is about 6.400 s and 234.375 Hz, with a measured amplitude near −14.27 dBFS.

Change **Window samples** to compare time and frequency resolution. A
longer window separates closer frequencies and spreads brief events across
more time. **Hop samples** controls the spacing between columns. The saved
probe uses this example's coordinates, so update it if you change the grid.
The display range changes the color preview. **Decibels** carries the
numeric values for downstream tools.

The example uses an 11.25-second recording of a pneumatic drill by ldezem.
The Commons Ogg is converted to mono 16-bit PCM at 16 kHz. The included
WAV supports offline replay. [Recording and CC0 declaration](https://commons.wikimedia.org/w/index.php?title=File:Pneumatic_drill_-_The_Cleveland_Pneumatic_Tool_Company.ogg&oldid=722679438) · [Source and derivative hashes](provenance.json).

This graph adapts the static time-frequency display in
[OpenCV's audio spectrogram tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/audio_spectrogram.py)
at 70bf1653, under the [Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
See the [WAV spectrogram guide](../../../docs/audio-spectrogram.md) for the
input limits and numerical scale.
