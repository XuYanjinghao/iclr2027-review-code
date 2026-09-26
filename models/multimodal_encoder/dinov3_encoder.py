"""
DINOv3视觉编码器

支持从本地权重加载DINOv3 ViT-B/16模型
优先使用本地文件，避免网络下载
支持 LoRA（低秩适配）微调
"""

import os
from typing import Optional
import torch
import torch.nn as nn
from pathlib import Path

# 设置torch.hub缓存目录
TORCH_HUB_DIR = os.path.expanduser('~/.cache/torch/hub')
DINOV3_CACHE_DIR = os.path.join(TORCH_HUB_DIR, 'facebookresearch_dinov3_main')
DINOV2_CACHE_DIR = os.path.join(TORCH_HUB_DIR, 'facebookresearch_dinov2_main')
os.environ['TORCH_HOME'] = os.path.expanduser('~/.cache/torch')
os.environ['HF_HUB_OFFLINE'] = '1'  # Hugging Face离线模式

def _load_dino_from_cache(model_name='dinov3_vitb16', pretrained=False):
    """从本地缓存直接加载DINO模型（不联网）
    
    通过将缓存目录添加到sys.path，直接导入hubconf
    优先使用DINOv3缓存，如果不存在则回退到DINOv2
    
    Args:
        model_name: 模型名称（如dinov3_vitb16, dinov2_vitb14）
        pretrained: 是否加载预训练权重
    """
    import sys
    
    # 确定使用哪个缓存目录
    use_dinov3 = 'dinov3' in model_name.lower() or 'vitb16' in model_name.lower()
    
    if use_dinov3 and os.path.exists(DINOV3_CACHE_DIR):
        cache_dir = DINOV3_CACHE_DIR
        print(f"  使用DINOv3本地缓存: {cache_dir}")
    elif os.path.exists(DINOV2_CACHE_DIR):
        cache_dir = DINOV2_CACHE_DIR
        print(f"  使用DINOv2本地缓存: {cache_dir}")
    else:
        return None
    
    # 将缓存目录添加到sys.path
    if cache_dir not in sys.path:
        sys.path.insert(0, cache_dir)
    
    try:
        # 直接导入hubconf
        import hubconf
        # 获取对应的模型创建函数
        model_fn = getattr(hubconf, model_name, None)
        if model_fn is not None:
            return model_fn(pretrained=pretrained)
        
        # 如果找不到精确匹配，尝试通用的vitb16
        if use_dinov3:
            model_fn = getattr(hubconf, 'dinov3_vitb16', None)
            if model_fn is not None:
                return model_fn(pretrained=pretrained)
        
        return None
    except Exception as e:
        print(f"  从缓存加载失败: {e}")
        return None
    finally:
        # 清理sys.path
        if cache_dir in sys.path:
            sys.path.remove(cache_dir)


class DINOv3VisionEncoder(nn.Module):
    """DINOv3视觉编码器
    
    Args:
        model_name: 模型名称 (dinov3_vitb16)
        pretrained_path: 预训练权重路径
        freeze: 是否冻结参数（默认True；apply_lora后会自动管理冻结状态）
    """
    
    def __init__(
        self,
        model_name: str = "dinov3_vitb16",
        pretrained_path: Optional[str] = None,
        freeze: bool = True,
    ):
        super().__init__()
        
        self.model_name = model_name
        self.freeze = freeze
        self._lora_enabled = False
        
        # 加载DINOv3模型
        self.vision_encoder = self._load_dinov3(model_name, pretrained_path)
        
        # 初始化时始终冻结所有参数，微调由 apply_lora() 控制
        self._freeze_base()
        
        print(f"DINOv3VisionEncoder 初始化:")
        print(f"  - 模型: {model_name}")
        print(f"  - 权重路径: {pretrained_path}")
        print(f"  - 输出维度: {self.hidden_size}")
    
    def _freeze_base(self) -> None:
        """冻结所有基础参数"""
        for param in self.vision_encoder.parameters():
            param.requires_grad = False
        self.vision_encoder.eval()
    
    def apply_lora(
        self,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
        target_modules: Optional[list[str]] = None,
    ) -> None:
        """对 vision_encoder 注入 LoRA adapter
        
        注入后只有 LoRA 的 A/B 矩阵有梯度，原始权重全部冻结。
        
        Args:
            r: LoRA 秩（越大容量越大，通常 4-16）
            lora_alpha: LoRA 缩放系数（通常设为 r 的 1-2 倍）
            lora_dropout: LoRA dropout 概率
            target_modules: 要注入 LoRA 的模块名列表，None 时自动检测 attention QKV/proj
        """
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError:
            raise ImportError("apply_lora 需要安装 peft 库：pip install peft")
        
        if self._lora_enabled:
            print("⚠️  LoRA 已注入，跳过重复调用")
            return
        
        # 自动检测 DINOv3/DINOv2 的 attention 线性层名称
        if target_modules is None:
            target_modules = self._detect_lora_target_modules()
        
        print(f"  LoRA target_modules: {target_modules}")
        
        lora_config = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias="none",
        )
        
        # get_peft_model 会自动冻结原始参数，只让 LoRA A/B 可训练
        self.vision_encoder = get_peft_model(self.vision_encoder, lora_config)
        self._lora_enabled = True
        self.freeze = False  # LoRA 模式下不再强制 eval
        
        trainable, total = self._count_lora_params()
        print(f"  LoRA注入完成: 可训练参数 {trainable:,} / 总参数 {total:,} ({100*trainable/total:.2f}%)")
    
    def _detect_lora_target_modules(self) -> list[str]:
        """自动检测 DINOv3/DINOv2 ViT 中可注入 LoRA 的线性层名称"""
        candidate_names = {"qkv", "proj", "fc1", "fc2"}
        found: set[str] = set()
        for name, module in self.vision_encoder.named_modules():
            if isinstance(module, nn.Linear):
                leaf = name.split(".")[-1]
                if leaf in candidate_names:
                    found.add(leaf)
        # 优先只注入 attention 层（qkv + proj），FFN 可选
        attn_modules = [m for m in ("qkv", "proj") if m in found]
        if attn_modules:
            return attn_modules
        # 若找不到标准名称，回退到全部找到的线性层短名
        return list(found) if found else ["qkv", "proj"]
    
    def _count_lora_params(self) -> tuple[int, int]:
        trainable = sum(p.numel() for p in self.vision_encoder.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.vision_encoder.parameters())
        return trainable, total
    
    def get_lora_state_dict(self) -> dict:
        """获取 LoRA adapter 权重（用于 checkpoint 保存，体积极小）"""
        if not self._lora_enabled:
            return {}
        from peft import get_peft_model_state_dict
        return get_peft_model_state_dict(self.vision_encoder)
    
    def load_lora_state_dict(self, state_dict: dict) -> None:
        """从 checkpoint 恢复 LoRA adapter 权重"""
        if not self._lora_enabled:
            raise RuntimeError("请先调用 apply_lora() 再恢复 LoRA 权重")
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(self.vision_encoder, state_dict)
    
    def freeze_encoder(self) -> None:
        """冻结所有参数（含 LoRA）"""
        self._freeze_base()
        self.freeze = True
    
    def _load_dinov3(self, model_name: str, pretrained_path: Optional[str] = None):
        """加载DINOv3 ViT-B/16模型
        
        使用与mycode 1.18相同的方法：
        1. 用torch.hub.load加载架构（pretrained=False）
        2. 用load_state_dict加载本地权重
        """
        import torch.hub
        
        # 设置torch.hub缓存目录
        torch.hub.set_dir(TORCH_HUB_DIR)
        
        # 如果提供了本地权重
        if pretrained_path and Path(pretrained_path).exists():
            print(f"✓ 检测到本地DINOv3权重: {pretrained_path}")
            
            # 优先尝试从本地缓存加载架构
            model = None
            
            # 方法1: 从本地缓存加载（不联网，最快）
            print("从本地缓存加载模型架构...")
            model = _load_dino_from_cache(model_name, pretrained=False)
            
            if model is not None:
                print(f"✓ 成功从本地缓存加载架构（无需网络）")
            else:
                # 本地缓存不可用时，不要错误地用 dinov2_vitb14(14x14 patch) 作为骨架，
                # 否则会与 ViT-B/16 权重产生 shape mismatch（例如 patch_embed.proj）。
                print("本地缓存不可用，改用本地ViT-B/16架构构建（无需网络）...")
                model = self._build_vit_b16_architecture()
            
            # 加载本地权重
            print("加载本地权重文件...")
            state_dict = torch.load(pretrained_path, map_location='cpu')
            
            # 处理可能的嵌套结构
            if 'model' in state_dict:
                state_dict = state_dict['model']
            elif 'state_dict' in state_dict:
                state_dict = state_dict['state_dict']
            
            # 加载权重
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
            
            if missing_keys:
                print(f"  ⚠️ 缺失的键: {len(missing_keys)} 个")
            
            if unexpected_keys:
                print(f"  ⚠️ 多余的键: {len(unexpected_keys)} 个")
            
            print("✓ 成功加载DINOv3本地权重")
            print(f"  模型: {model_name}")
            print(f"  权重: {Path(pretrained_path).name}")
            
            return model
        
        else:
            # 如果没有本地权重，使用torch.hub下载
            print("⚠️ 未找到本地权重文件")

            # 对 dinov3_vitb16，静默回退到 dinov2_vitb14 会改变 patch 数量
            # (224/14)^2 = 256，而当前 Stage-1/Stage-2 配置按 ViT-B/16 的 196 patch 设计。
            if 'vitb16' in model_name.lower() or 'dinov3' in model_name.lower():
                raise FileNotFoundError(
                    "未找到 DINOv3 ViT-B/16 权重文件，已停止加载以避免静默回退到 ViT-B/14。\n"
                    f"收到路径: {pretrained_path}\n"
                    "请检查配置中的 dinov3_weights 是否指向实际存在的 "
                    "`weights/DINOv3/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`。"
                )

            print("从torch.hub下载预训练模型...")
            try:
                model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', pretrained=True)
                print("✓ 成功下载DINOv2 ViT-B/14模型")
                return model
            except Exception as e:
                print(f"❌ torch.hub下载失败: {e}")
                raise RuntimeError(f"无法加载视觉编码器: {e}")
    
    def _build_vit_b16_architecture(self):
        """手动构建ViT-B/16架构（完全避免网络下载）"""
        print("  使用本地ViT-B/16架构定义...")
        
        # 方法1（优先）: 使用本地vit_architecture.py中定义的ViT-B/16架构
        # 这完全避免任何网络请求
        try:
            print("  尝试从本地vit_architecture模块加载...")
            from models.multimodal_encoder.vit_architecture import build_vit_b16
            model = build_vit_b16()
            print("  ✓ 成功从本地vit_architecture模块加载ViT-B/16架构")
            return model
        except Exception as e:
            print(f"  ⚠️ 本地vit_architecture模块不可用: {str(e)[:100]}")
        
        # 方法2（备选）: 尝试从本地torch.hub缓存加载
        try:
            print("  尝试从本地torch.hub缓存加载...")
            import torch.hub
            torch.hub.set_dir(os.path.expanduser('~/.cache/torch/hub'))
            
            model = torch.hub.load(
                'facebookresearch/dinov2', 
                'dinov2_vitb14', 
                pretrained=False,
                force_reload=False,
                skip_validation=True
            )
            
            # 修改patch_embed层以适配16x16 patch size
            model.patch_embed.proj = nn.Conv2d(
                in_channels=3,
                out_channels=768,
                kernel_size=16,
                stride=16,
                padding=0
            )
            
            print("  ✓ 从torch.hub本地缓存加载成功")
            return model
            
        except Exception as e:
            print(f"  ⚠️ torch.hub缓存不可用: {str(e)[:100]}")
        
        # 方法3（最后备选）: 最小化的简化版本
        print("  使用简化的ViT-B/16架构...")
        
        class MinimalViTB16(nn.Module):
            """最小化的ViT-B/16架构（仅用于加载权重）"""
            def __init__(self):
                super().__init__()
                # Patch embedding
                self.patch_embed = nn.Module()
                self.patch_embed.proj = nn.Conv2d(3, 768, kernel_size=16, stride=16)
                
                # Position embedding
                self.pos_embed = nn.Parameter(torch.zeros(1, 197, 768))  # 196 patches + 1 cls
                self.cls_token = nn.Parameter(torch.zeros(1, 1, 768))
                
                # Transformer blocks
                self.blocks = nn.ModuleList([
                    nn.TransformerEncoderLayer(
                        d_model=768, 
                        nhead=12, 
                        dim_feedforward=3072,
                        batch_first=True
                    )
                    for _ in range(12)
                ])
                
                self.norm = nn.LayerNorm(768)
            
            def forward(self, x):
                B = x.shape[0]
                x = self.patch_embed.proj(x)
                x = x.flatten(2).transpose(1, 2)  # [B, N, D]
                
                cls_tokens = self.cls_token.expand(B, -1, -1)
                x = torch.cat([cls_tokens, x], dim=1)
                x = x + self.pos_embed
                
                for block in self.blocks:
                    x = block(x)
                
                x = self.norm(x)
                return x
        
        print("  ✓ 简化架构构建成功")
        return MinimalViTB16()
    
    def forward(self, images: torch.Tensor, return_cls: bool = False) -> torch.Tensor:
        """前向传播
        
        Args:
            images: [B, C, H, W] 或 [B, T, C, H, W] 输入图像，uint8 [0,255] 或 float [0,1]
            return_cls: 是否返回CLS token（用于意图支路），否则返回patch tokens（用于执行主体）
        Returns:
            如果 return_cls=True: [B, D] 或 [B, T, D] CLS token（全局特征）
            如果 return_cls=False: [B, N_patches, D] 或 [B, T, N_patches, D] patch tokens
        """
        if self.freeze:
            self.vision_encoder.eval()
        
        # 处理批次维度
        original_shape = images.shape
        if len(images.shape) == 5:  # [B, T, C, H, W]
            B, T, C, H, W = images.shape
            images = images.view(B * T, C, H, W)
            has_time_dim = True
        else:
            B = images.shape[0]
            has_time_dim = False
        
        # 图像归一化：uint8 [0,255] → float32 [0,1] → ImageNet 标准化
        # DINOv2/v3 期望输入为经过 ImageNet mean/std 归一化的 float32 图像
        # 若调用方已在外部完成归一化（float 输入），则跳过，避免重复归一化
        if images.dtype == torch.uint8:
            images = images.float() / 255.0
            mean = torch.tensor([0.485, 0.456, 0.406], device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
            images = (images - mean) / std
        
        # 提取特征
        try:
            cls_token = None
            patch_tokens = None
            
            # 方法1: 使用 forward_features 获取所有token
            if hasattr(self.vision_encoder, 'forward_features'):
                # 确保输入dtype与模型权重一致
                model_dtype = next(self.vision_encoder.parameters()).dtype
                images = images.to(dtype=model_dtype)
                outputs = self.vision_encoder.forward_features(images)
                # forward_features 可能返回 dict 或 tensor
                if isinstance(outputs, dict):
                    # DINOv2/v3 返回字典格式
                    if 'x_norm_clstoken' in outputs:
                        cls_token = outputs['x_norm_clstoken']  # [B, D]
                    if 'x_norm_patchtokens' in outputs:
                        patch_tokens = outputs['x_norm_patchtokens']  # [B, N, D]
                    elif 'x_prenorm' in outputs:
                        # x_prenorm 包含 CLS + patches: [B, N+1, D]
                        full_tokens = outputs['x_prenorm']
                        if cls_token is None:
                            cls_token = full_tokens[:, 0]  # CLS token
                        patch_tokens = full_tokens[:, 1:]  # patch tokens
                    
                    if return_cls and cls_token is None:
                        raise ValueError(f"dict中找不到CLS token: {outputs.keys()}")
                    if not return_cls and patch_tokens is None:
                        raise ValueError(f"dict中找不到patch tokens: {outputs.keys()}")
                        
                elif isinstance(outputs, torch.Tensor):
                    if outputs.dim() == 3:
                        # [B, N+1, D] 格式
                        cls_token = outputs[:, 0]  # [B, D]
                        patch_tokens = outputs[:, 1:]  # [B, N, D]
                    else:
                        raise ValueError(f"forward_features返回维度异常: {outputs.shape}")
                else:
                    raise ValueError(f"未知的forward_features输出类型: {type(outputs)}")
                    
            # 方法2: 使用 get_intermediate_layers（仅返回patch tokens）
            elif hasattr(self.vision_encoder, 'get_intermediate_layers') and not return_cls:
                outputs = self.vision_encoder.get_intermediate_layers(images, n=1, reshape=False)
                if isinstance(outputs, (list, tuple)) and len(outputs) > 0:
                    patch_tokens = outputs[-1]  # [B, N, D]
                else:
                    patch_tokens = outputs
                    
            else:
                # 方法3: 直接调用forward
                outputs = self.vision_encoder(images)
                
                if isinstance(outputs, dict):
                    if 'x_norm_clstoken' in outputs:
                        cls_token = outputs['x_norm_clstoken']
                    if 'x_norm_patchtokens' in outputs:
                        patch_tokens = outputs['x_norm_patchtokens']
                elif hasattr(outputs, 'last_hidden_state'):
                    cls_token = outputs.last_hidden_state[:, 0]
                    patch_tokens = outputs.last_hidden_state[:, 1:]
                elif isinstance(outputs, torch.Tensor):
                    if outputs.dim() == 3:
                        cls_token = outputs[:, 0]
                        patch_tokens = outputs[:, 1:]
                    elif outputs.dim() == 2:
                        # 仅CLS token
                        cls_token = outputs
                        if not return_cls:
                            print(f"警告: DINOv3返回全局特征[B, D]而非 patch tokens")
                            patch_tokens = self._extract_patch_tokens(images)
                    else:
                        raise ValueError(f"未知的tensor维度: {outputs.shape}")
                else:
                    raise ValueError(f"未知的输出格式: {type(outputs)}")
            
            # 根据 return_cls 选择返回值
            if return_cls:
                features = cls_token
                if features is None:
                    raise ValueError("无法获取CLS token")
                if features.dim() != 2:
                    raise ValueError(f"CLS token维度异常: 期望2维 [B, D], 实际 {features.shape}")
            else:
                features = patch_tokens
                if features is None:
                    raise ValueError("无法获取patch tokens")
                if features.dim() != 3:
                    raise ValueError(f"patch tokens维度异常: 期望3维 [B, N, D], 实际 {features.shape}")
                
        except Exception as e:
            print(f"警告: DINOv3前向传播失败: {e}")
            import traceback
            traceback.print_exc()
            # 返回零特征
            B_T = images.shape[0]
            if return_cls:
                features = torch.zeros(B_T, 768, device=images.device, dtype=images.dtype)
            else:
                features = torch.zeros(B_T, self.num_patches, 768, device=images.device, dtype=images.dtype)
        
        # 恢复时间维度
        if has_time_dim:
            if return_cls:
                # CLS: [B*T, D] -> [B, T, D]
                features = features.view(B, T, features.shape[-1])
            else:
                # Patches: [B*T, N, D] -> [B, T, N, D]
                if features.dim() == 3:
                    features = features.view(B, T, features.shape[1], features.shape[2])
                else:
                    print(f"警告: 特征维度异常: {features.shape}")
                    features = torch.zeros(B, T, self.num_patches, 768, device=images.device, dtype=images.dtype)
        
        return features
    
    def forward_cls(self, images: torch.Tensor) -> torch.Tensor:
        """获取CLS token（全局语义特征）- 用于意图支路
        
        Args:
            images: [B, C, H, W] 或 [B, T, C, H, W] 输入图像
        Returns:
            cls_features: [B, D] 或 [B, T, D] CLS token
        """
        return self.forward(images, return_cls=True)
    
    def forward_patches(self, images: torch.Tensor) -> torch.Tensor:
        """获取patch tokens（空间细节特征）- 用于执行主体条件
        
        Args:
            images: [B, C, H, W] 或 [B, T, C, H, W] 输入图像
        Returns:
            patch_features: [B, N_patches, D] 或 [B, T, N_patches, D] patch tokens
        """
        return self.forward(images, return_cls=False)
    
    def _extract_patch_tokens(self, images: torch.Tensor) -> torch.Tensor:
        """备用方法: 通过重新进行前向传播获取patch tokens
        
        这个方法手动执行patch embedding和transformer层
        """
        model = self.vision_encoder
        
        # Patch embedding
        x = model.patch_embed(images)  # [B, N, D]
        
        # 添加CLS token
        cls_token = model.cls_token.expand(images.shape[0], -1, -1)
        x = torch.cat([cls_token, x], dim=1)  # [B, N+1, D]
        
        # 添加位置编码
        x = x + model.pos_embed
        
        # 通过transformer层
        for blk in model.blocks:
            x = blk(x)
        
        # Layer norm
        x = model.norm(x)
        
        # 去除CLS token
        return x[:, 1:]  # [B, N, D]
    
    @property
    def hidden_size(self) -> int:
        """输出特征维度"""
        if hasattr(self.vision_encoder, 'config'):
            return self.vision_encoder.config.hidden_size
        else:
            # DINOv2 ViT-B/14默认768
            return 768
    
    @property
    def num_patches(self) -> int:
        """Patch数量"""
        # 检查实际的patch size
        if hasattr(self.vision_encoder, 'patch_embed'):
            patch_size = self.vision_encoder.patch_embed.proj.kernel_size[0]
            num_patches = (224 // patch_size) ** 2
            return num_patches
        else:
            # 默认：ViT-B/16: 224x224 / 16 = 14x14 = 196
            return 196
    
    def train(self, mode: bool = True):
        """训练模式"""
        super().train(mode)
        if self.freeze or not self._lora_enabled:
            # 未注入 LoRA 或明确冻结时，强制保持 eval
            self.vision_encoder.eval()
        else:
            # LoRA 模式：显式让内部 peft 模型进入 train，使 LoRA dropout 生效
            self.vision_encoder.train(mode)
        return self
