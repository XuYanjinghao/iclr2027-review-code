"""
动作块执行器模块

提供两种动作块执行策略:
1. ActionChunkBroker: 简单的动作块分发器（类似 openpi）
   - 预测一次，分步执行
   - 执行完 action_horizon 步后重新预测
   
2. TemporalEnsembleExecutor: 带时间集成的动作块执行器
   - 每 exec_horizon 步重新预测
   - 对重叠时间步的多个预测值进行加权平均（指数衰减）
   - 提供更平滑、稳定的动作输出

参考:
- openpi: ActionChunkBroker
- ACT (Action Chunking Transformer): Temporal Ensemble
"""

from typing import Dict, Optional, Callable
from collections import deque
import numpy as np
import torch


class ActionChunkBroker:
    """简单的动作块分发器
    
    模型预测完整动作块（pred_horizon步），但只执行 action_horizon 步后重新预测。
    这是 openpi 风格的实现，不带时间集成。
    
    Args:
        policy_fn: 策略函数，输入观测返回动作序列 [pred_horizon, action_dim]
        pred_horizon: 模型预测的时间步数
        action_horizon: 实际执行的时间步数（执行完后重新预测）
    
    Example:
        >>> broker = ActionChunkBroker(model.predict, pred_horizon=50, action_horizon=25)
        >>> for obs in observations:
        ...     action = broker.get_action(obs)  # 返回单步动作
        ...     env.step(action)
    """
    
    def __init__(
        self,
        policy_fn: Callable,
        pred_horizon: int = 50,
        action_horizon: int = 25
    ):
        self.policy_fn = policy_fn
        self.pred_horizon = pred_horizon
        self.action_horizon = min(action_horizon, pred_horizon)
        
        self._action_buffer: Optional[np.ndarray] = None
        self._cur_step: int = 0
    
    def get_action(self, obs: Dict) -> np.ndarray:
        """获取单步动作
        
        Args:
            obs: 观测字典（传递给 policy_fn）
        Returns:
            action: [action_dim] 单步动作
        """
        # 如果缓存为空或已执行完，重新预测
        if self._action_buffer is None:
            action_chunk = self.policy_fn(obs)  # [pred_horizon, action_dim]
            if isinstance(action_chunk, torch.Tensor):
                action_chunk = action_chunk.cpu().numpy()
            # 去掉 batch 维度（如果有）
            if action_chunk.ndim == 3:
                action_chunk = action_chunk[0]  # [pred_horizon, action_dim]
            self._action_buffer = action_chunk
            self._cur_step = 0
        
        # 获取当前步动作
        action = self._action_buffer[self._cur_step]
        self._cur_step += 1
        
        # 检查是否需要重新预测
        if self._cur_step >= self.action_horizon:
            self._action_buffer = None
        
        return action
    
    def reset(self):
        """重置状态（新 episode 开始时调用）"""
        self._action_buffer = None
        self._cur_step = 0


class TemporalEnsembleExecutor:
    """带时间集成的动作块执行器
    
    实现 ACT (Action Chunking Transformer) 论文中的时间集成策略:
    - 每 exec_horizon 步重新预测
    - 对重叠时间步的多个预测值进行指数加权平均
    - 距离当前时间步越近的预测权重越大
    
    这种策略能显著提升动作的平滑性和稳定性。
    
    Args:
        policy_fn: 策略函数，输入观测返回动作序列 [pred_horizon, action_dim]
        pred_horizon: 模型预测的时间步数
        exec_horizon: 每次执行的时间步数（执行完后重新预测）
        temporal_weight: 时间加权衰减因子（0-1之间，越大越平滑）
                        - 0.0: 只使用最新预测
                        - 1.0: 所有预测等权重
                        - 推荐: 0.01（ACT论文默认值）
        use_exponential: 是否使用指数衰减（True）或线性衰减（False）
    
    Example:
        >>> executor = TemporalEnsembleExecutor(
        ...     model.predict, 
        ...     pred_horizon=50, 
        ...     exec_horizon=8,
        ...     temporal_weight=0.01
        ... )
        >>> for obs in observations:
        ...     action = executor.get_action(obs)  # 返回平滑后的单步动作
        ...     env.step(action)
    
    时间集成原理:
        假设 pred_horizon=50, exec_horizon=8:
        - t=0: 预测 a[0:50]
        - t=8: 预测 a[8:58]，此时 t=8~49 有两次预测，进行加权平均
        - t=16: 预测 a[16:66]，此时 t=16~49 有三次预测...
        
        权重计算（指数衰减）:
        - 对于时间步 t，预测越新权重越大
        - w(k) = exp(-temporal_weight * k)，k 是预测的"年龄"
    """
    
    def __init__(
        self,
        policy_fn: Callable,
        pred_horizon: int = 50,
        exec_horizon: int = 8,
        temporal_weight: float = 0.01,
        use_exponential: bool = True
    ):
        self.policy_fn = policy_fn
        self.pred_horizon = pred_horizon
        self.exec_horizon = min(exec_horizon, pred_horizon)
        self.temporal_weight = temporal_weight
        self.use_exponential = use_exponential
        
        # 动作缓存: 存储 (global_timestep, action_chunk) 对
        # global_timestep 是该预测对应的起始时间步
        self._action_chunks: deque = deque()
        self._global_step: int = 0
        self._steps_since_predict: int = 0
    
    def _compute_weight(self, age: int) -> float:
        """计算预测的权重
        
        Args:
            age: 预测的"年龄"（距离预测时刻的步数）
        Returns:
            weight: 权重值
        """
        if self.use_exponential:
            # 指数衰减: w = exp(-temporal_weight * age)
            return np.exp(-self.temporal_weight * age)
        else:
            # 线性衰减: w = max(0, 1 - temporal_weight * age)
            return max(0.0, 1.0 - self.temporal_weight * age)
    
    def _ensemble_actions(self, target_step: int) -> np.ndarray:
        """对目标时间步的所有预测进行加权平均
        
        Args:
            target_step: 目标全局时间步
        Returns:
            action: [action_dim] 加权平均后的动作
        """
        weighted_sum = None
        total_weight = 0.0
        
        for predict_step, action_chunk in self._action_chunks:
            # 检查该预测是否覆盖目标时间步
            local_idx = target_step - predict_step
            if 0 <= local_idx < self.pred_horizon:
                # 计算权重：预测越新，权重越大
                age = self._global_step - predict_step
                weight = self._compute_weight(age)
                
                action = action_chunk[local_idx]
                if weighted_sum is None:
                    weighted_sum = weight * action
                else:
                    weighted_sum += weight * action
                total_weight += weight
        
        if weighted_sum is None or total_weight == 0:
            raise RuntimeError(f"No valid prediction for step {target_step}")
        
        return weighted_sum / total_weight
    
    def _cleanup_old_chunks(self):
        """清理过期的预测（不再覆盖当前时间步的预测）"""
        while self._action_chunks:
            predict_step, _ = self._action_chunks[0]
            # 如果最老的预测已经无法覆盖当前时间步，移除它
            if predict_step + self.pred_horizon <= self._global_step:
                self._action_chunks.popleft()
            else:
                break
    
    def get_action(self, obs: Dict) -> np.ndarray:
        """获取单步动作（带时间集成）
        
        Args:
            obs: 观测字典（传递给 policy_fn）
        Returns:
            action: [action_dim] 时间集成后的单步动作
        """
        # 检查是否需要新的预测
        need_predict = (
            len(self._action_chunks) == 0 or  # 首次预测
            self._steps_since_predict >= self.exec_horizon  # 达到执行窗口
        )
        
        if need_predict:
            action_chunk = self.policy_fn(obs)  # [pred_horizon, action_dim]
            if isinstance(action_chunk, torch.Tensor):
                action_chunk = action_chunk.cpu().numpy()
            # 去掉 batch 维度（如果有）
            if action_chunk.ndim == 3:
                action_chunk = action_chunk[0]
            
            # 添加新预测到缓存
            self._action_chunks.append((self._global_step, action_chunk))
            self._steps_since_predict = 0
            
            # 清理过期预测
            self._cleanup_old_chunks()
        
        # 时间集成：对当前时间步的所有预测进行加权平均
        action = self._ensemble_actions(self._global_step)
        
        # 更新计数器
        self._global_step += 1
        self._steps_since_predict += 1
        
        return action
    
    def reset(self):
        """重置状态（新 episode 开始时调用）"""
        self._action_chunks.clear()
        self._global_step = 0
        self._steps_since_predict = 0
    
    @property
    def num_cached_predictions(self) -> int:
        """返回当前缓存的预测数量"""
        return len(self._action_chunks)


class ActionExecutorFactory:
    """动作执行器工厂类
    
    根据配置创建合适的动作执行器
    """
    
    @staticmethod
    def create(
        policy_fn: Callable,
        pred_horizon: int = 50,
        exec_horizon: int = 8,
        mode: str = "temporal_ensemble",
        temporal_weight: float = 0.01
    ):
        """创建动作执行器
        
        Args:
            policy_fn: 策略函数
            pred_horizon: 预测时间步数
            exec_horizon: 执行时间步数
            mode: 执行模式
                - "simple": 简单分发，无时间集成
                - "temporal_ensemble": 带时间集成（推荐）
            temporal_weight: 时间集成权重衰减因子
        Returns:
            executor: 动作执行器实例
        """
        if mode == "simple":
            return ActionChunkBroker(
                policy_fn=policy_fn,
                pred_horizon=pred_horizon,
                action_horizon=exec_horizon
            )
        elif mode == "temporal_ensemble":
            return TemporalEnsembleExecutor(
                policy_fn=policy_fn,
                pred_horizon=pred_horizon,
                exec_horizon=exec_horizon,
                temporal_weight=temporal_weight
            )
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'simple' or 'temporal_ensemble'")
