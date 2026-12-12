# LOGOS visual-word matches

Open [matching_panel.json](matching_panel.json) and select **Run Once**.
The second panel is shifted **12 px right and 10 px up**, with a section
replaced by look-alike parts. In **Review matches**, green lines agree with
the fitted shift and red lines mark outliers. The fit recovers the known
translation to within **0.01 px** on this fixture.

The vocabulary alone proposes **10,219** pairs, of which **398** agree with
the known shift within 2 px. LOGOS retains **63** pairs, with **60** within
the same tolerance. This raises precision from **3.9% to 95.2%**. Run
[lookalike_panel.json](lookalike_panel.json) to compare an independently
generated panel with the same part design. Only **4** of **10,658** candidate
pairs survive, below the example's **40**-pair pass threshold.

## Using the block

Wire two **Visual local features** blocks and one **Load visual-word model**
block to **LOGOS visual-word matches**. Use the same SIFT or ORB settings
that trained the vocabulary. The example ships a pinned 16-word SIFT
codebook trained on the separate `vocabulary-training.png` panel.
All four panels are original synthetic fixtures covered by the repository
license.

**Max word distance** can reject weak assignments before spatial matching.
Each image needs at least six assigned keypoints for OpenCV's five-neighbor
verification. The result keeps both image frames, the original feature row
indices and the descriptor distance for each surviving pair. A feature may
participate in several pairs. Use **Review feature matches** to inspect them
and **Estimate affine transform** to estimate a consistent pose. The
`build_example.py` script regenerates the assets and projects.
[OpenCV LOGOS reference](https://docs.opencv.org/5.0/extra_modules/xfeatures2d_match.html#matchlogos)
