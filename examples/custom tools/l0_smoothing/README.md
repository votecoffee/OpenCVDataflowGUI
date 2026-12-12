# L0 image smoothing

Open [l0_smoothing.json](l0_smoothing.json) and choose **Run Once**. Compare the
Gaussian baseline with two L0 smoothing strengths on a textured 16-bit signal.
The known main step is 27,900 intensity levels, and the five-pixel stripe has
a contrast of 5,800 levels.

| Image | RMSE against the clean target | Main step | Stripe contrast |
| --- | ---: | ---: | ---: |
| Textured input | 1,269.8 | 27,935.3 | 5,745.6 |
| Gaussian baseline | 1,637.0 | 4,734.2 | 3,130.0 |
| L0, lambda 0.001 | 103.2 | 27,893.6 | 5,692.3 |
| L0, lambda 0.02 | 761.2 | 27,888.2 | 0.6 |

The main step averages the boundary difference between columns 82 and 83.
Stripe contrast compares the mean of columns 121–123 with columns 116–118 over
rows 26–60. The region branch uses the weaker smoothing strength inside the
rectangle and retains the original pixels outside it.

The block appears in **Custom → Image processing → Filters**. Both backends
solve the same L0 gradient problem with zero outward differences at the
image borders. **Lambda weight** sets the cost of retaining a gradient.
**Kappa** controls how quickly the solver increases the gradient-fit penalty.
The block preserves sample depth and alpha. [Original L0 smoothing method](https://jiaya.me/file/archive/projects/L0smoothing/)

**Backend** defaults to `scipy`. Choose `opencv_dct` to run the cosine
transforms in OpenCV. Symmetric extension on odd axes gives the same
cosine modes, and the block counts the reflected workspace against its
transform budget. Both backends support single rows and columns. The
OpenCV branch in the example uses lambda 0.001 and checks agreement with
SciPy within two 16-bit intensity levels. SciPy ran faster on the tested
raster sizes, especially on odd axes.

The direct `ximgproc.l0Smooth` call returned an all-zero grayscale step
on both the OpenCV 5.0.0 contrib wheel and an isolated source build.
Its spatial gradient and divergence use different border conditions
with a periodic frequency-domain solve. The qualified backend uses
OpenCV's `dct` and `idct` with the block's matched gradient and adjoint.
[OpenCV L0 source](https://github.com/opencv/opencv_contrib/blob/5.0.0/modules/ximgproc/src/l0_smooth.cpp)
and [OpenCV cosine transform API](https://docs.opencv.org/5.0/main_modules/core_array.html).

Both engines matched a separately assembled dense reference with even,
odd, singleton and color inputs. The native backend recovered the
27,900-level step at about 27,893 levels in both builds. The maximum
difference from SciPy on the 16-bit target was one level on the contrib
wheel and two on the isolated build.

The graph, builder and synthetic images are original MIT assets. Regenerate
them from the repository root with the example builder.

    python "examples/custom tools/l0_smoothing/build_example.py" --output "examples/custom tools/l0_smoothing"
