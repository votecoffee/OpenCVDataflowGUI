# Data attribution

The recorded Gazebo captures depict T-LESS model 13, with fixed-joint assisted grasping. T. Hodaň, P. Haluza, Š. Obdržálek, J. Matas, M. Lourakis and X. Zabulis, *T-LESS: An RGB-D Dataset for 6D Pose Estimation of Texture-less Objects*, WACV 2017. The model and derived part appearance are licensed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). [Dataset and license declaration](https://cmp.felk.cvut.cz/t-less/)

The capture builder verifies the original simulation member hashes, preserves the registered color and pose records, encodes axial depth at 0.05 mm per count, and overlays the measured footprint. The bin uses the fixture floor and a 2 mm inset from the authored wall boundary. Robot imagery uses Universal Robots ROS 2 Description 4.3.1, UR5e, by Universal Robots A/S and contributors under BSD-3-Clause. [Retained license notice](UR_DESCRIPTION_LICENSE.txt)

The camera-movement control uses generated planar foreground and floor surfaces. Each depth raster represents the first surface measured on that camera ray.
