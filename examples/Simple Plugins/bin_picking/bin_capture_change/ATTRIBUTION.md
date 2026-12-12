# Data attribution

**Recorded simulation.** The retained before and after captures depict the T-LESS model 13 CAD geometry in an authored Gazebo bin fixture with fixed-joint grasp assistance. T. Hodaň, P. Haluza, Š. Obdržálek, J. Matas, M. Lourakis and X. Zabulis, *T-LESS: An RGB-D Dataset for 6D Pose Estimation of Texture-less Objects*, WACV 2017. The original model and derived part appearance are licensed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). [Dataset and license declaration](https://cmp.felk.cvut.cz/t-less/)

The authoring script verified the published cell 6 capture and fixture hashes, converted the recorded float axial depth to uint16 at 0.05 mm per count, and copied the original registered simulator colors. The bin volume comes from the authored fixture with a 2 mm wall inset. The source hashes, frame identifiers and independent simulated placement outcome accompany the example.

Robot imagery uses Universal Robots ROS 2 Description 4.3.1, UR5e, by Universal Robots A/S and contributors under BSD-3-Clause. [Retained license notice](UR_DESCRIPTION_LICENSE.txt)

**Generated controls.** The flat floor, raised surface and missing-return patch were generated for this example. The overlays are software renderings of the measured comparison.
