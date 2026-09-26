# Allegro Hand V3 模型说明（MJCF）

该模型需要 MuJoCo 2.2.2 或更高版本。

## 概览

本目录包含 [Wonik Robotics](https://www.wonikrobotics.com/) 开发的 [Allegro Hand v3](https://www.wonikrobotics.com/research-robot-hand) 简化 MJCF 机器人描述，同时包含右手和左手版本。模型来源于公开的 [URDF description](https://github.com/simlabrobotics/allegro_hand_ros/blob/master/allegro_hand_description/)，并被转换为适合 MuJoCo 使用的资源。

<p float="left">
  <img src="allegro_hand.png" width="400">
</p>

## URDF 到 MJCF 的处理步骤

1. 在 [URDF](https://github.com/simlabrobotics/allegro_hand_ros/blob/master/allegro_hand_description/allegro_hand_description_right.urdf) 的 `<robot>` 节点中加入 `<mujoco> <compiler discardvisual="false"/> </mujoco>`，以保留 visual geometries。
2. 将 URDF 加载到 MuJoCo，并保存为对应的 MJCF。
3. 增加 base body。
4. 手动编辑 MJCF，把公共属性抽取到 `<default>` 段。
5. 增加 `<exclude>`，避免 palm 和 fingers 之间发生碰撞。
6. 增加位置控制 actuator。
7. 将全局 density 缩放到 `1000 * actual_mass / current_mass`。
8. 增加 `scene_left.xml` 和 `scene_right.xml`，其中包含机器人、物体、带纹理地面、skybox 和 haze。

## 许可证

这些模型使用 [BSD-2-Clause License](LICENSE)。
