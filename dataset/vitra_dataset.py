#!/usr/bin/env python
# coding=utf-8
"""
VITRA数据集适配器

功能:
- 适配VITRA官方数据加载器到Dex项目的第二阶段训练
- 支持同任务交叉训练(意图片段 × 执行片段)
- 使用文本信息确认同一任务

数据划分逻辑（Episode级别隔离）:
1. 先按Episode级别划分: 80%训练，20%验证
2. 训练集内部做交叉组合: N个Episodes → N*(N-1)个配对
3. 验证集内部做交叉组合: M个Episodes → M*(M-1)个配对
4. 验证集的所有Episode对模型来说都是"未见过的"
"""

import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
import torch
from torch.utils.data import Dataset
import random

# 添加VITRA数据加载器路径
vitra_dataset_path = Path(__file__).parent / "vitra" / "dataset"
sys.path.insert(0, str(vitra_dataset_path))

from human_dataset import EpisodicDatasetCore



class VitraStage2Dataset(Dataset):
    """VITRA数据集用于Stage-2训练
    
    特点:
    - 基于VITRA官方的EpisodicDatasetCore
    - 支持同任务交叉组合训练
    - 意图输入: 完整episode
    - 执行输入: 另一个episode的前30帧
    
    数据划分逻辑（Episode级别隔离）:
    - 训练集和验证集的Episodes完全隔离
    - 各自内部做交叉组合: N个Episodes → N*(N-1)个配对
    - 验证时看到的Intent和Actor都是全新的
    """
    
    def __init__(
        self,
        video_root: str,
        annotation_file: str,
        label_folder: str,
        training_path: Optional[str] = None,
        statistics_path: Optional[str] = None,
        split_file: Optional[str] = None,
        is_train: bool = True,
        action_past_window_size: int = 0,
        action_future_window_size: int = 15,
        image_past_window_size: int = 0,
        image_future_window_size: int = 0,
        augmentation: bool = True,
        target_image_height: int = 224,
        action_type: str = "angle",
        use_rel: bool = False,
        rel_mode: str = "step",
        cross_combination: bool = True,
        same_task_only: bool = True,
        video_frame_cache_size: int = 512,
        episode_cache_size: int = 1024,
    ):
        """初始化VITRA Stage-2数据集
        
        数据划分逻辑:
        1. 从plit_file读取该split的episode_ids列表
        2. 按任务分组，对同一任务的episodes做交叉组合
        3. 生成 (intent_episode, actor_episode) 配对列表
        4. __len__() 返回配对数量，而不是帧数
        
        Args:
            video_root: 视频根目录
            annotation_file: 标注文件路径
            label_folder: episode标注文件夹
            split_file: 划分索引文件路径（包含train_episode_ids和val_episode_ids）
            is_train: 是否为训练集
            cross_combination: 是否启用交叉组合
            same_task_only: 是否仅组合同一任务的episodes
            其他参数: 见原有文档
        """
        # 设置视频帧缓存大小
        from dataset.vitra.dataset.video_utils import set_video_cache_size
        set_video_cache_size(video_frame_cache_size)
        
        self.is_train = is_train
        self.cross_combination = cross_combination
        self.same_task_only = same_task_only
        self.target_image_height = target_image_height
        
        # 创建底层数据集
        self.core_dataset = EpisodicDatasetCore(
            video_root=video_root,
            annotation_file=annotation_file,
            label_folder=label_folder,
            training_path=training_path,
            statistics_path=statistics_path,
            augmentation=augmentation,
            target_image_height=target_image_height,
            action_type=action_type,
            use_rel=use_rel,
            action_past_window_size=action_past_window_size,
            action_future_window_size=action_future_window_size,
            image_past_window_size=image_past_window_size,
            image_future_window_size=image_future_window_size,
            rel_mode=rel_mode,
            load_images=True,
            clip_len=None,
        )
        
        # 从plit_file加载train/val的episode_ids
        self.episode_ids = set()
        if split_file:
            split_file = Path(split_file)
            if split_file.exists():
                with open(split_file, 'r') as f:
                    split_data = json.load(f)
                
                if is_train:
                    self.episode_ids = set(split_data['train_episode_ids'])
                    split_name = "训练集"
                else:
                    self.episode_ids = set(split_data['val_episode_ids'])
                    split_name = "验证集"
                    
                print(f"\n✅ 加载{split_name}Episode列表: {len(self.episode_ids)}个 episodes")
            else:
                print(f"⚠️  划分文件不存在: {split_file}")
                # 回退：使用所有episodes
                self.episode_ids = set(self.core_dataset.index_to_episode_id)
        else:
            # 没有指定split_file，使用所有episodes
            self.episode_ids = set(self.core_dataset.index_to_episode_id)
            print(f"⚠️  未指定划分文件，使用所有{len(self.episode_ids)}个episodes")
        
        # 构建任务到episodes的映射，然后生成配对列表
        self._build_task_mapping_and_pairs()
        
        print(f"\n✅ VITRA Stage-2数据集初始化完成")
        print(f"   Episodes数量: {len(self.episode_ids)}")
        print(f"   配对数量: {len(self.pairs)} (交叉组合)")
        print(f"   同任务限制: {same_task_only}")
    
    def _build_task_mapping_and_pairs(self):
        """构建任务映射并生成配对列表
        
        核心逻辑:
        1. 扫描当前split中的所有episodes，按任务分组
        2. 对于每个任务，如果有N个episodes，生成N*(N-1)个有序配对
        3. 保存配对列表供__getitem__使用
        
        配对格式: (intent_episode_id, actor_episode_id)
        """
        # 缓存文件名（区分train/val）
        split_suffix = '_train' if self.is_train else '_val'
        cache_file = Path(self.core_dataset.label_folder).parent / f'task_pairs_cache{split_suffix}.json'
        
        # 尝试从缓存加载
        if cache_file.exists():
            print(f"✅ 从缓存加载配对列表: {cache_file}")
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    cache_data = json.load(f)
                
                # 检查缓存是否过期（episode_ids是否匹配）
                cached_episode_ids = set(cache_data.get('episode_ids', []))
                if cached_episode_ids == self.episode_ids:
                    self.task_to_episodes = cache_data['task_to_episodes']
                    self.episode_to_task = cache_data['episode_to_task']
                    self.pairs = [tuple(p) for p in cache_data['pairs']]  # 转换为tuple
                    print(f"   有效任务数: {len(self.task_to_episodes)}")
                    print(f"   配对数: {len(self.pairs)}")
                    return
                else:
                    print(f"   缓存过期（episode_ids不匹配），重新构建...")
            except Exception as e:
                print(f"⚠️  缓存加载失败: {e}，将重新构建")
        
        # 没有缓存或缓存无效，需要构建
        print(f"\n正在构建任务映射和配对列表...")
        print(f"   扫描episodes数量: {len(self.episode_ids)}")
        
        self.task_to_episodes = {}  # task_text -> [episode_id1, episode_id2, ...]
        self.episode_to_task = {}   # episode_id -> task_text
        
        # 扫描所有episodes，按任务分组
        from tqdm import tqdm
        for episode_id in tqdm(list(self.episode_ids), desc="扫描episodes"):
            try:
                epi, _, _ = self.core_dataset._load_or_cache_episode(episode_id)
                
                # 使用主手的第一个文本作为任务标识
                anno_type = epi.get('anno_type', 'right')
                text_info = epi.get('text', {})
                
                if anno_type in text_info and len(text_info[anno_type]) > 0:
                    task_text = text_info[anno_type][0][0]  # (text, (start, end))
                    
                    if task_text not in self.task_to_episodes:
                        self.task_to_episodes[task_text] = []
                    self.task_to_episodes[task_text].append(episode_id)
                    self.episode_to_task[episode_id] = task_text
            except Exception as e:
                print(f"\n⚠️  跳过episode {episode_id}: {e}")
        
        # 过滤只有一个episode的任务（无法交叉组合）
        valid_tasks = {
            task: episodes for task, episodes in self.task_to_episodes.items()
            if len(episodes) > 1
        }
        self.task_to_episodes = valid_tasks
        
        # 生成配对列表: 对于每个任务，N个episodes生成N*(N-1)个配对
        self.pairs = []
        for task, episodes in self.task_to_episodes.items():
            for intent_ep in episodes:
                for actor_ep in episodes:
                    if intent_ep != actor_ep:  # 不能自己和自己配对
                        self.pairs.append((intent_ep, actor_ep))
        
        print(f"\n✅ 任务映射和配对构建完成:")
        print(f"   有效任务数: {len(self.task_to_episodes)}")
        if len(self.task_to_episodes) > 0:
            print(f"   平均每任务episodes数: {np.mean([len(eps) for eps in self.task_to_episodes.values()]):.2f}")
        print(f"   总配对数: {len(self.pairs)}")
        
        # 保存缓存
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'episode_ids': list(self.episode_ids),
                    'task_to_episodes': self.task_to_episodes,
                    'episode_to_task': self.episode_to_task,
                    'pairs': self.pairs,
                }, f, ensure_ascii=False, indent=2)
            print(f"✅ 缓存已保存到: {cache_file}")
        except Exception as e:
            print(f"⚠️  缓存保存失败: {e}")
    
    def _resize_image(self, image):
        """将图傯resize，保持长宽比，短边变成target_size，然后center crop成正方形
        
        Args:
            image: numpy array [H, W, 3] 或 [T, H, W, 3]
        Returns:
            resized image: [target_size, target_size, 3] 或 [T, target_size, target_size, 3]
        """
        from PIL import Image as PILImage
        
        target_size = self.target_image_height
        
        def resize_and_crop_single(img):
            """resize单张图像，保持长宽比，短边变为target_size，然后center crop"""
            pil_img = PILImage.fromarray(img.astype(np.uint8))
            h, w = img.shape[:2]
            if h < w:
                # 高度是短边
                new_h = target_size
                new_w = int(w * target_size / h)
            else:
                # 宽度是短边
                new_w = target_size
                new_h = int(h * target_size / w)
            pil_img = pil_img.resize((new_w, new_h), PILImage.Resampling.BILINEAR)
            
            # Center crop to target_size x target_size
            resized = np.array(pil_img)
            h_new, w_new = resized.shape[:2]
            top = (h_new - target_size) // 2
            left = (w_new - target_size) // 2
            cropped = resized[top:top+target_size, left:left+target_size]
            return cropped
        
        if image.ndim == 3:
            # [H, W, 3]
            return resize_and_crop_single(image)
        elif image.ndim == 4:
            # [T, H, W, 3]
            resized = [resize_and_crop_single(image[i]) for i in range(image.shape[0])]
            return np.stack(resized, axis=0)
        else:
            raise ValueError(f"Unexpected image shape: {image.shape}")
    
    def __len__(self):
        """返回配对数量（而不是帧数）
        
        这确保了train和val的进度条正确反映各自的样本数量
        """
        return len(self.pairs)
    
    def __getitem__(self, idx):
        """获取一个训练样本
        
        新逻辑:
        1. 从self.pairs[idx]获取(intent_episode_id, actor_episode_id)
        2. 加载两个episode的数据
        3. 返回组合后的样本
        
        Returns:
            dict: 包含intent_demo, actor_demo, action_gt等字段
        """
        max_retries = 5
        for retry in range(max_retries):
            try:
                return self._get_item_impl(idx)
            except Exception as e:
                if retry < max_retries - 1:
                    if retry == 0:
                        print(f"Warning: Failed to load pair {idx} (attempt {retry+1}/{max_retries}): {e}")
                    # 随机选择另一个配对
                    idx = random.randint(0, len(self.pairs) - 1)
                else:
                    raise RuntimeError(f"Failed to load sample after {max_retries} attempts") from e
    
    def _get_item_impl(self, idx):
        """获取一个训练样本的实际实现
        
        核心逻辑:
        1. 从self.pairs[idx]获取(intent_episode_id, actor_episode_id)
        2. intent_episode: 加载完整episode作为意图输入
        3. actor_episode: 加载前30帧作为上下文，后续H帧作为预测目标
        
        Returns:
            dict: 包含intent_demo, actor_demo, action_gt等字段
        """
        # 从配对列表获取intent和actor的episode_id
        intent_episode_id, actor_episode_id = self.pairs[idx]
        
        # 加载两个episode的元数据，确定帧范围
        intent_epi, _, _ = self.core_dataset._load_or_cache_episode(intent_episode_id)
        actor_epi, _, _ = self.core_dataset._load_or_cache_episode(actor_episode_id)
        
        T_intent = len(intent_epi['extrinsics'])
        T_actor = len(actor_epi['extrinsics'])
        
        # Intent演示: 随机选择一个起始帧，加载一段窗口
        intent_frame_id = random.randint(0, max(0, T_intent - self.core_dataset.action_future_window_size - 1))
        
        intent_sample = self.core_dataset.get_item_frame(
            intent_episode_id,
            intent_frame_id,
            action_past_window_size=self.core_dataset.action_past_window_size,
            action_future_window_size=self.core_dataset.action_future_window_size,
            image_past_window_size=self.core_dataset.image_past_window_size,
            image_future_window_size=self.core_dataset.image_future_window_size,
            rel_mode=self.core_dataset.rel_mode,
            load_images=True,
        )
        
        # Actor演示: 前30帧作为上下文，后续H帧作为目标
        context_frames = 30
        H = self.core_dataset.action_future_window_size + 1  # +1因为包括当前帧
        required_frames = context_frames + H
        
        # 选择起始帧（留出足够的后续帧）
        if T_actor > required_frames:
            actor_frame_id = random.randint(0, T_actor - required_frames)
        else:
            actor_frame_id = 0
            required_frames = T_actor
            H = max(1, T_actor - context_frames)
        
        actor_sample = self.core_dataset.get_item_frame(
            actor_episode_id,
            actor_frame_id,
            action_past_window_size=0,
            action_future_window_size=required_frames - 1,
            image_past_window_size=0,
            image_future_window_size=0,
            rel_mode=self.core_dataset.rel_mode,
            load_images=True,
        )
        
        # 分割actor_sample的动作: 前30帧作为输入，后续帧作为目标
        actor_action_full = actor_sample['action_list']  # [T_total, action_dim]
        T_total = actor_action_full.shape[0]
        
        if T_total > context_frames:
            actor_action_input = actor_action_full[:context_frames]  # [30, action_dim]
            action_gt = actor_action_full[context_frames:]  # [H, action_dim]
            actor_mask_input = actor_sample['action_mask'][:context_frames]  # [30, 2]
        else:
            # episode太短，降级处理
            actor_action_input = actor_action_full
            action_gt = actor_action_full[-1:]
            actor_mask_input = actor_sample['action_mask']
        
        # 在worker进程中进行resize
        intent_images_resized = self._resize_image(intent_sample['image_list'])
        actor_image_resized = self._resize_image(actor_sample['image_list'][0]) if 'image_list' in actor_sample else None
        
        result = {
            'intent_demo': {
                'image_list': intent_images_resized,
                'action_list': intent_sample['action_list'],
                'action_mask': intent_sample['action_mask'],
                'current_state': intent_sample['current_state'],
                'current_state_mask': intent_sample['current_state_mask'],
            },
            'actor_demo': {
                'image': actor_image_resized,
                'action_list': actor_action_input,
                'action_mask': actor_mask_input,
                'current_state': actor_sample['current_state'],
                'current_state_mask': actor_sample['current_state_mask'],
            },
            'action_gt': action_gt,
            'instruction': intent_sample['instruction'],
            'fov': intent_sample.get('fov', np.array([60.0, 60.0])),
            'intrinsics': intent_sample.get('intrinsics', np.eye(3)),
        }
        
        return result


class DataCollatorForStage2:
    """Stage-2数据整理器
    
    将VITRA数据集的输出转换为模型输入格式，支持 batch_size > 1
    注意：图像已在worker进程中处理好，这里只需要做数据整合
    """
    
    def __init__(self, target_size=224):
        """
        Args:
            target_size: 目标图像尺寸(正方形) - 仅用于验证
        """
        self.target_size = target_size
    
    def __call__(self, batch):
        """整理batch数据，支持动态padding
            
        Args:
            batch: list of dict
            
        Returns:
            dict: 整理后的batch数据，包含padding mask
        """
        batch_size = len(batch)
            
        # 获取每个样本的序列长度
        intent_action_lens = [sample['intent_demo']['action_list'].shape[0] for sample in batch]
        actor_action_lens = [sample['actor_demo']['action_list'].shape[0] for sample in batch]
        action_gt_lens = [sample['action_gt'].shape[0] for sample in batch]
            
        # 计算最大长度
        max_intent_len = max(intent_action_lens)
        max_actor_len = max(actor_action_lens)
        max_gt_len = max(action_gt_lens)
            
        # 获取维度信息
        action_dim = batch[0]['intent_demo']['action_list'].shape[-1]
        state_dim = batch[0]['intent_demo']['current_state'].shape[-1]
            
        # 初始化batched tensors
        intent_images_list = []
        intent_actions = torch.zeros(batch_size, max_intent_len, action_dim)
        intent_masks = torch.zeros(batch_size, max_intent_len, 2)
        intent_padding_masks = torch.zeros(batch_size, max_intent_len, dtype=torch.bool)  # True表示有效
            
        actor_images = []
        actor_actions = torch.zeros(batch_size, max_actor_len, action_dim)
        actor_masks = torch.zeros(batch_size, max_actor_len, 2)
        actor_padding_masks = torch.zeros(batch_size, max_actor_len, dtype=torch.bool)
            
        actor_states = torch.zeros(batch_size, state_dim)
        actor_state_masks = torch.zeros(batch_size, 2)
            
        action_gts = torch.zeros(batch_size, max_gt_len, action_dim)
        action_gt_padding_masks = torch.zeros(batch_size, max_gt_len, dtype=torch.bool)
            
        instructions = []
            
        # 填充每个样本
        for i, sample in enumerate(batch):
            # Intent demo - 使用左对齐、右侧 padding（DiT/Actor 标准）
            intent_len = intent_action_lens[i]
            intent_img = torch.from_numpy(sample['intent_demo']['image_list']).float() / 255.0
            intent_images_list.append(intent_img)
                
            intent_actions[i, :intent_len] = torch.from_numpy(sample['intent_demo']['action_list']).float()
            intent_masks[i, :intent_len] = torch.from_numpy(sample['intent_demo']['action_mask'])
            intent_padding_masks[i, :intent_len] = True
                
            # Actor demo - 同样左对齐、右侧 padding
            actor_len = actor_action_lens[i]
            if sample['actor_demo']['image'] is not None:
                actor_img = torch.from_numpy(sample['actor_demo']['image']).float() / 255.0
            else:
                actor_img = None
            actor_images.append(actor_img)
                
            actor_actions[i, :actor_len] = torch.from_numpy(sample['actor_demo']['action_list']).float()
            actor_masks[i, :actor_len] = torch.from_numpy(sample['actor_demo']['action_mask'])
            actor_padding_masks[i, :actor_len] = True
                
            actor_states[i] = torch.from_numpy(sample['actor_demo']['current_state']).float()
            actor_state_masks[i] = torch.from_numpy(sample['actor_demo']['current_state_mask'])
                
            # Action GT - 左对齐、右侧 padding
            gt_len = action_gt_lens[i]
            action_gts[i, :gt_len] = torch.from_numpy(sample['action_gt']).float()
            action_gt_padding_masks[i, :gt_len] = True
                
            instructions.append(sample['instruction'])
            
        # Stack images (假设所有样本的图像尺寸相同)
        # Intent images: [B, T_sparse, H, W, 3]
        intent_images = torch.stack(intent_images_list, dim=0)
            
        # Actor images: [B, H, W, 3]
        actor_images_tensor = torch.stack(actor_images, dim=0) if all(img is not None for img in actor_images) else None
            
        result = {
            'intent_demo': {
                'image_list': intent_images,
                'action_list': intent_actions,
                'action_mask': intent_masks,
                'padding_mask': intent_padding_masks,  # 新增：padding mask
                'current_state': actor_states,  # 注意：使用actor的state
                'current_state_mask': actor_state_masks,
            },
            'actor_demo': {
                'image': actor_images_tensor,
                'action_list': actor_actions,
                'action_mask': actor_masks,
                'padding_mask': actor_padding_masks,  # 新增：padding mask
                'current_state': actor_states,
                'current_state_mask': actor_state_masks,
            },
            'action_gt': action_gts,
            'action_gt_padding_mask': action_gt_padding_masks,  # 新增：GT padding mask
            'instruction': instructions,  # list of strings
        }
            
        return result
