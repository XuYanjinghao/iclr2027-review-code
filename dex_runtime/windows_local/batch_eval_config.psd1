@{
    conda_env_path = 'D:\conda_envs\dexjoco'
    # 可以填写一个或多个权重文件路径；脚本会按照这里的顺序依次测试。
    checkpoint_path = @(
        "D:\code\v2_stage2_encoded_state_latent_space_REPA_h50_randobj_pick_bucket_20260806_153959_ema_checkpoint_step_60000\ema_checkpoint_step_60000.pth"
    )
    # 'auto' 会根据检查点目录自动选择普通或固定意图分支的 REPA-H50 推理配置。
    policy_config = 'auto'
    stats_path = ''
    demo_path = 'D:\code\DexJoCo-Datasets-LeRobot-converted'
    config_set = 'rand_obj'
    # 留空表示自动选择：randobj_<task> 单任务检查点只验证对应任务，其他检查点验证全部六项任务。
    tasks = @('pick_bucket')
    runs_per_task = 10
    seed = 0
    # 0 表示由 strict scheduler 根据 latency p95 动态选择 controller horizon。
    return_horizon = 0
    # strict_rtc 使用 PI 原始 inference-time RTC；不要求 RTC 专用训练或 checkpoint metadata。
    execution_mode = 'strict_rtc'
    controller_hz = 50
    policy_hz = 20
    rtc_strategy = 'pi_vjp'
    # PI 记号中的执行区间 s（policy steps）；本次测试 s=25，H=50。
    rtc_execute_horizon = 25
    # 允许 scheduler 使用实测约 24 policy steps 的 RTC 延迟，不再截断为默认 12。
    max_rtc_delay_steps = 25
    rtc_prefix_attention_schedule = 'exp'
    rtc_max_guidance_weight = 5.0
    latency_safety_margin_ms = 40
    # 0 表示不限制墙钟动作间隔；例如 20 表示相邻动作目标至少间隔约 20 ms。
    action_interval_ms = 0
    # Strict mode does timestamp resampling; this legacy knob is ignored there.
    action_interpolation_steps = 1
    max_steps_per_episode = 0
    randomize_dynamics = $false
    zero_proprio = $false
    record_video = $true
    trust_legacy_checkpoint_normalizer = $false
    allow_mismatched_checkpoint_normalizer = $false
    output_root = 'outputs\simulation_batch'
    # 留空表示使用检查点文件的父目录名。
    batch_name = ''
}
