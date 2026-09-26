"""
数据加载器单元测试

测试TaskLevelDataset和CrossCombinationDataset的功能
"""

import os
import sys
import pytest
import torch
import numpy as np
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from dataset.task_lerobot_dataset import TaskLeRobotDataset, MultiTaskLeRobotDataset
from dataset.cross_combination_dataset import CrossCombinationDataset
from dataset.augmentation import DataAugmentation


class TestTaskLevelDataset:
    """测试TaskLevelDataset"""
    
    @pytest.fixture
    def dataset_path(self):
        """测试数据集路径"""
        return '/path/to/workspace/data/processed_data_lerobot_v2/TACO'
    
    def test_load_dataset(self, dataset_path):
        """测试数据集加载"""
        if not os.path.exists(dataset_path):
            pytest.skip(f"数据集路径不存在: {dataset_path}")
        
        dataset = TaskLeRobotDataset(
            dataset_path=dataset_path,
            split='train',
            stage='stage1'
        )
        
        assert len(dataset) > 0, "数据集为空"
        assert len(dataset.task_datasets) > 0, "没有加载到任务"
        
        print(f"✓ 加载数据集成功: {len(dataset)} episodes, {len(dataset.task_datasets)} tasks")
    
    def test_get_item(self, dataset_path):
        """测试获取单个样本"""
        if not os.path.exists(dataset_path):
            pytest.skip(f"数据集路径不存在: {dataset_path}")
        
        dataset = TaskLeRobotDataset(
            dataset_path=dataset_path,
            split='train',
            stage='stage1'
        )
        
        if len(dataset) == 0:
            pytest.skip("数据集为空")
        
        sample = dataset[0]
        
        # 检查必要字段
        assert 'demo_vision_features' in sample
        assert 'demo_action' in sample
        assert 'valid_mask' in sample
        assert 'task_id' in sample
        
        # 检查形状
        assert sample['demo_action'].shape[-1] == 324, "动作维度应该是324（双手）"
        
        print(f"✓ 样本加载成功:")
        print(f"  demo_vision_features: {sample['demo_vision_features'].shape}")
        print(f"  demo_action: {sample['demo_action'].shape}")
        print(f"  valid_mask: {sample['valid_mask'].shape}")
        print(f"  task_id: {sample['task_id']}")
    
    def test_task_filtering(self, dataset_path):
        """测试任务过滤"""
        if not os.path.exists(dataset_path):
            pytest.skip(f"数据集路径不存在: {dataset_path}")
        
        # 加载所有任务
        full_dataset = TaskLeRobotDataset(
            dataset_path=dataset_path,
            split='train',
            stage='stage1'
        )
        
        if len(full_dataset.task_datasets) < 2:
            pytest.skip("任务数少于2，无法测试过滤")
        
        # 获取第一个任务ID
        first_task = list(full_dataset.task_datasets.keys())[0]
        
        # 仅加载第一个任务
        filtered_dataset = TaskLeRobotDataset(
            dataset_path=dataset_path,
            task_filter=[first_task],
            split='train',
            stage='stage1'
        )
        
        assert len(filtered_dataset.task_datasets) == 1
        assert first_task in filtered_dataset.task_datasets
        
        print(f"✓ 任务过滤成功: 仅加载 {first_task}")
    
    def test_same_task_episodes(self, dataset_path):
        """测试获取同任务episodes"""
        if not os.path.exists(dataset_path):
            pytest.skip(f"数据集路径不存在: {dataset_path}")
        
        dataset = TaskLeRobotDataset(
            dataset_path=dataset_path,
            split='train',
            stage='stage1'
        )
        
        if len(dataset) == 0:
            pytest.skip("数据集为空")
        
        # 获取第一个episode的同任务episodes
        same_task_eps = dataset.get_same_task_episodes(0)
        
        assert len(same_task_eps) > 0
        assert 0 in same_task_eps
        
        # 验证所有同任务episodes确实属于同一任务
        task_id = dataset.episodes[0]['task_id']
        for ep_idx in same_task_eps:
            assert dataset.episodes[ep_idx]['task_id'] == task_id
        
        print(f"✓ 同任务episodes查询成功: 任务 {task_id} 有 {len(same_task_eps)} episodes")


class TestCrossCombinationDataset:
    """测试CrossCombinationDataset"""
    
    @pytest.fixture
    def dataset_path(self):
        """测试数据集路径"""
        return '/path/to/workspace/data/processed_data_lerobot_v2/TACO'
    
    def test_load_dataset(self, dataset_path):
        """测试交叉组合数据集加载"""
        if not os.path.exists(dataset_path):
            pytest.skip(f"数据集路径不存在: {dataset_path}")
        
        dataset = CrossCombinationDataset(
            dataset_path=dataset_path,
            min_episodes_per_task=2,
            horizon=50,
            context_frames=30,
            split='train'
        )
        
        assert len(dataset) > 0, "交叉组合数据集为空"
        
        stats = dataset.get_task_statistics()
        print(f"✓ 交叉组合数据集加载成功:")
        print(f"  总组合数: {stats['total_combinations']}")
        print(f"  任务数: {stats['num_tasks']}")
    
    def test_get_item(self, dataset_path):
        """测试获取交叉组合样本"""
        if not os.path.exists(dataset_path):
            pytest.skip(f"数据集路径不存在: {dataset_path}")
        
        dataset = CrossCombinationDataset(
            dataset_path=dataset_path,
            min_episodes_per_task=2,
            horizon=50,
            context_frames=30,
            split='train'
        )
        
        if len(dataset) == 0:
            pytest.skip("交叉组合数据集为空")
        
        sample = dataset[0]
        
        # 检查必要字段
        assert 'intent_demo' in sample
        assert 'actor_demo' in sample
        assert 'action_gt' in sample
        assert 'task_id' in sample
        
        # 检查intent_demo
        assert 'img' in sample['intent_demo']
        assert 'action' in sample['intent_demo']
        assert 'valid_mask' in sample['intent_demo']
        
        # 检查actor_demo
        assert 'img' in sample['actor_demo']
        assert 'proprio' in sample['actor_demo']
        
        # 检查形状
        assert sample['intent_demo']['action'].shape[-1] == 324
        assert sample['actor_demo']['proprio'].shape[0] == 30  # context_frames
        assert sample['action_gt'].shape[0] == 50  # horizon
        assert sample['action_gt'].shape[-1] == 324
        
        print(f"✓ 交叉组合样本加载成功:")
        print(f"  intent_demo.img: {sample['intent_demo']['img'].shape}")
        print(f"  intent_demo.action: {sample['intent_demo']['action'].shape}")
        print(f"  actor_demo.img: {sample['actor_demo']['img'].shape}")
        print(f"  actor_demo.proprio: {sample['actor_demo']['proprio'].shape}")
        print(f"  action_gt: {sample['action_gt'].shape}")
        print(f"  task_id: {sample['task_id']}")
    
    def test_cross_combination_logic(self, dataset_path):
        """测试交叉组合逻辑"""
        if not os.path.exists(dataset_path):
            pytest.skip(f"数据集路径不存在: {dataset_path}")
        
        dataset = CrossCombinationDataset(
            dataset_path=dataset_path,
            min_episodes_per_task=2,
            horizon=50,
            context_frames=30,
            split='train'
        )
        
        if len(dataset) == 0:
            pytest.skip("交叉组合数据集为空")
        
        # 验证交叉组合：意图和执行不是同一个episode
        for i in range(min(10, len(dataset))):
            comb = dataset.combinations[i]
            assert comb['intent_ep_idx'] != comb['actor_ep_idx'], \
                "意图和执行不能是同一个episode"
        
        print(f"✓ 交叉组合逻辑验证成功")


class TestDataAugmentation:
    """测试数据增强"""
    
    @pytest.fixture
    def augmentor(self):
        """创建数据增强器"""
        return DataAugmentation(seed=42)
    
    @pytest.fixture
    def test_data(self):
        """创建测试数据"""
        image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        mano_data = np.random.randn(324).astype(np.float32)
        return image, mano_data
    
    def test_mirror_augment(self, augmentor, test_data):
        """测试镜像增强"""
        image, mano_data = test_data
        
        aug_img, aug_mano = augmentor.mirror_augment(image, mano_data, bimanual=True)
        
        assert aug_img.shape == image.shape
        assert aug_mano.shape == mano_data.shape
        assert not np.array_equal(aug_img, image), "镜像后图像应该改变"
        
        print(f"✓ 镜像增强测试通过")
    
    def test_depth_scale(self, augmentor, test_data):
        """测试深度缩放"""
        image, mano_data = test_data
        
        aug_img, aug_mano = augmentor.depth_scale(image, mano_data)
        
        assert aug_img.shape == image.shape
        assert aug_mano.shape == mano_data.shape
        
        print(f"✓ 深度缩放测试通过")
    
    def test_inplane_rotation(self, augmentor, test_data):
        """测试平面内旋转"""
        image, mano_data = test_data
        
        aug_img, aug_mano = augmentor.inplane_rotation(image, mano_data)
        
        assert aug_img.shape == image.shape
        assert aug_mano.shape == mano_data.shape
        
        print(f"✓ 平面内旋转测试通过")
    
    def test_random_augmentation(self, augmentor, test_data):
        """测试随机增强"""
        image, mano_data = test_data
        
        aug_img, aug_mano = augmentor.apply_random_augmentation(
            image, mano_data,
            prob_mirror=0.5,
            prob_depth_scale=0.5,
            prob_inplane_rot=0.5
        )
        
        assert aug_img.shape == image.shape
        assert aug_mano.shape == mano_data.shape
        
        print(f"✓ 随机增强测试通过")


def run_all_tests():
    """运行所有测试"""
    print("\n" + "="*60)
    print("数据加载器单元测试")
    print("="*60)
    
    # 运行pytest
    pytest.main([__file__, '-v', '-s'])


if __name__ == '__main__':
    run_all_tests()
