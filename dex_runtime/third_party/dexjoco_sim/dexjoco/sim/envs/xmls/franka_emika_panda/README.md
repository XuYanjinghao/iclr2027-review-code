# Franka Emika Panda 模型说明（MJCF）

该模型需要 MuJoCo 2.3.3 或更高版本。

## 概览

本目录包含 [Franka Emika Panda](https://www.franka.de/) 的简化 MJCF 机器人描述。模型来源于 Franka Emika 公开发布的 [URDF description](https://github.com/frankaemika/franka_ros/tree/develop/franka_description)，并被转换为适合 MuJoCo 使用的资源。

<p float="left">
  <img src="panda.png" width="400">
</p>

## URDF 到 MJCF 的处理步骤

1. 使用 [Blender](https://www.blender.org/) 将 DAE [mesh 文件](https://github.com/frankaemika/franka_ros/tree/develop/franka_description/meshes/visual)转换为 OBJ 格式。
2. 使用 [`obj2mjcf`](https://github.com/kevinzakka/obj2mjcf) 处理 `.obj` 文件。
3. 删除 `link0` 子 mesh 中完全平坦的 `link0_6`。
4. 使用 [V-HACD](https://github.com/kmammou/v-hacd) 对 `link5` 的 STL collision [mesh 文件](https://github.com/frankaemika/franka_ros/tree/develop/franka_description/meshes/collision)做凸分解。
5. 在 [URDF](https://github.com/frankaemika/franka_ros/tree/develop/franka_description/robots) 的 `<robot>` 节点中加入 `<mujoco> <compiler discardvisual="false"/> </mujoco>`，以保留 visual geometries。
6. 将 URDF 加载到 MuJoCo，并保存为对应的 MJCF。
7. 按 [inertial.yaml](https://github.com/frankaemika/franka_ros/blob/develop/franka_description/robots/common/inertial.yaml) 匹配惯性参数。
8. 在 base 上增加 tracking light。
9. 手动编辑 MJCF，把公共属性抽取到 `<default>` 段。
10. 增加 `<exclude>`，避免 `link7` 和 `link8` 之间发生碰撞。
11. 为 fingertips 手动设计 collision geoms。
12. 为机械臂增加位置控制 actuator。
13. 增加 equality constraint，让左夹爪手指跟随右夹爪手指位置。
14. 增加 tendon，把力平均分配给两个手指，并增加作用在该 tendon 上的位置 actuator。
15. 增加 `scene.xml`，其中包含机器人、带纹理地面、skybox 和 haze。

## 许可证

该模型使用 [Apache-2.0 License](LICENSE)。
