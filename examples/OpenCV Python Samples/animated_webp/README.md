# Assemble and play animated WebP

The two projects recreate [OpenCV's animation tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/imgcodecs/animations.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE). They use ten numbered counter frames.
Every frame has a 200 ms duration.

## Assemble the animation

Open [the assembly project](assemble_webp.json) and click **Run All**.
The source collects ten numbered PNGs in order. **Build the lossless WebP**
encodes the group and verifies the stored samples and timing. **Decode and
inspect the animation** exposes the ordered frames and their durations.
Its thumbnail is frame 5.

To write a file, connect the group to **Write animation file**, select WebP,
set **Duration mode** to Uniform with **Default duration** at 200 ms, and
choose a new `.webp` path. The saved assembly graph encodes in memory.

## Play the animation

Open [the playback project](play_webp.json). **Run All** releases every
frame once. **Continuous** loops the clip, and **Stop** interrupts a timing
wait. **Info** reports each frame's index, presentation time, duration, and
playback cycle. The filmstrip retains the ten frame tickets so you can open
individual frames afterward.

The source defaults to real-time playback speed. You can use its **Speed**
parameter to replay faster or slower. The clock keeps the last frame's
duration between cycles. It follows the app's replay mode and reports the
file's loop count in **Info**.

## Fixtures

[The animated WebP](assets/frame_counter.webp) and the individual frames
are original 256 × 128 BGRA test assets under this repository's MIT license.
The WebP stores all ten frames at 200 ms each and an infinite loop count
for image viewers.

| Asset | SHA-256 |
| --- | --- |
| frame-00.png | 0cff284b5f3f65478596371eaf08de84444244cfa1600767d2f6040c2639aa93 |
| frame-01.png | b946274f1d4fdae8f9b84c96244bcda501fcfbc02a57e4dac922b950b4408036 |
| frame-02.png | a5a28c14f8e4cd0f34fdf70fc25da60e02811372e06a4939bf064d5facbe907a |
| frame-03.png | 3b0c4afb8dcf28a5c100eb2e022b65bfe6ee2a590250b1f993b63165e1ea5b1c |
| frame-04.png | 5bfa4872ac7b200539a458443aabc22202533d3142845776dc0ea0c45f88661d |
| frame-05.png | 02cb19d934e70dfc594c1cc1707728d77805228681f364fc279f5f1bb03e62da |
| frame-06.png | 489ed086a6e0b3afcc51e23c2bdcc51a3aa991d817b19d4710c4c5cb363711a7 |
| frame-07.png | ad9d758defdebe69216e8b075b71a725f94d7a4d0e44fa34dca481dcf420a769 |
| frame-08.png | eb38844eda7edc2536c7a777f005830eadbc2043122a1594d9412ff78b9b0f23 |
| frame-09.png | 12c55d5a27a2114292fbc09fbe78429e3a78ca29057805d9961931a6248fec45 |
| frame_counter.webp | 0e397e5802ea65031f6d11ece648a8733f13b999b6b1878619e522207760cb9f |
