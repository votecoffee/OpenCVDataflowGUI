# Compare local ICP solvers

Open [compare_icp.json](compare_icp.json) and press **Run** with the Open3D
extra installed. All three branches get the same curved source and target
crops and approximate starting pose. The independent checks use a 3 mm
verification radius for all branches. Open3D also uses it for its native
correspondence search. OpenCV uses its native rejection scale during refinement.

| Branch | Optimization |
| --- | --- |
| Open3D point-to-point | Euclidean distances between matched points |
| Open3D point-to-plane | Residuals along target normals |
| OpenCV point-to-plane | Existing OpenCV ICP refinement |

Expect 288 reciprocal pairs and six locally constrained pose axes. The known
translation is (1, −2, 4) mm. The Rodrigues rotation vector is
(0.004, −0.003, 0.006) radians. Each branch also reports the Euclidean RMSE
measured independently from its native solver. Select a branch to inspect
its accepted pose, report and color-coded correspondence preview.

Run the comparison from the repository root in the application environment.

```powershell
python "examples/Optional packages/Open3D/registration/benchmark.py" --repeats 5
```

The benchmark excludes its first graph run and reports warm block time in
Lean mode with pose error against known truth. Its timings apply to this
fixture and machine. Solver-specific parameters, convergence tests and
stopping points can differ.

The original MIT fixtures come from the
[OpenCV ICP example](<../../../opencv tools/icp_registration/README.md>).
See the [Open3D tool guide](../../../../docs/open3d-cloud-tools.md) for
configuration and diagnostic meanings.
