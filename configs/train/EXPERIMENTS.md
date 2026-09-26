# v2 实验配置约定

Stage-1 和 Stage-2 使用两个独立的主配置，不共享模型主配置：

```text
v2_stage1_base.yaml
├── v2_stage1_action_query.yaml
│   └── v2_stage1_action_query_vjepa_cached.yaml
└── v2_stage1_pretrain.yaml
    └── v2_stage1_pretrain_vjepa_cached.yaml

v2_stage2_base.yaml
├── v2_stage2_direct_state_latent_space.yaml
│   ├── v2_stage2_direct_state_action_space.yaml
│   │   └── v2_stage2_direct_state_action_space_true_action_d324.yaml
│   └── v2_stage2_direct_state_latent_space_true_action_d324.yaml
├── v2_stage2_encoded_state_latent_space.yaml
│   └── v2_stage2_encoded_state_latent_space_true_action_d324.yaml
│       └── v2_stage2_encoded_state_latent_space_REPA.yaml
└── v2_stage2_latent_policy.yaml  # 兼容别名，指向 direct
```

所有配置使用同一个训练入口：

```bash
python -m train.train --config configs/<experiment>.yaml
```

## 新增 Stage-2 模型实验

`direct_state_latent_space` 和 `encoded_state_latent_space` 是两个独立实验文件，均直接继承
`v2_stage2_base.yaml`。配置内部继续使用兼容的 `actor_conditioning_mode` 枚举；
共用的 Action-Query Stage-1 兼容模型图、数据源、缓存、DataLoader 默认值、loss 和训练参数
均由 base 维护。新的完整路线只声明相对 base 发生变化的参数：

```yaml
extends: v2_stage2_base.yaml

experiment:
  actor_conditioning_mode: direct_proprio_current_image  # 或 encoded_actor

runtime:
  config_path: configs/train/v2_stage2_my_model.yaml
  output_dir: outputs/v2_stage2_my_model
  checkpoint_dir: checkpoints/v2_stage2_my_model
  log_dir: logs/v2_stage2_my_model
  create_run_subdir: true
  run_name_prefix: v2_stage2_my_model

model:
  latent_dit_policy:
    proprio_conditioning: history  # 或 null

data:
  # 仅在路线的数据流确实不同时覆盖；不要重复写 base 中的共用字段。
  stage1_latent_cache:
    use_windows: false
```

`actor_conditioning_mode`、`proprio_conditioning` 和 window latent cache 会共同改变数据流；
子配置应选择最接近的父配置，并且只保留相对父配置真正新增或变化的叶子字段。
当前两条完整路线分别参考：

- `v2_stage2_direct_state_latent_space.yaml`
- `v2_stage2_encoded_state_latent_space.yaml`

`v2_stage2_direct_state_action_space.yaml` 是基于 direct 路线的单变量消融：
DiT 直接生成归一化 absolute D324 action chunk，保留 flow loss，并关闭 decoder loss 与
future visual target 加载。

## 覆盖规则

- mapping 递归合并。
- scalar 和 list 整体替换。
- `extends` 相对路径以当前 YAML 文件所在目录为基准。
- 所有 Stage-2 共用数据参数统一维护在 `v2_stage2_base.yaml`。
- 子配置不得重复声明与父配置同值的字段；路线特有的数据流开关除外。
- 小型消融可以继承最接近的完整模型实验；完整新模型应直接继承对应阶段的主配置。
