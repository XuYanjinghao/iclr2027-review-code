# 数据集转换器模块

本模块提供将各种原始手部数据集转换为任务级组织的LeRobot格式的转换器。

---

## 模块结构

```
converter/
├── base_converter.py          # 基类，提供通用转换框架
├── camera_alignment.py        # 相机对齐算法
├── augmentation.py            # 数据增强
├── taco_converter.py          # TACO数据集转换器
├── arctic_converter.py        # ARCTIC数据集转换器
├── dexybc_converter.py        # DexYCB数据集转换器
├── hoi4d_converter.py         # HOI4D数据集转换器
├── h2o_converter.py           # H2O数据集转换器
├── hot3d_converter.py         # HOT3D_Aria数据集转换器
├── egodex_converter.py        # EgoDex camera-v3 流式转换器
├── egoverse_converter.py      # EgoVerse Zarr v3 camera-v3 流式转换器
└── README.md                  # 本文档
```

---

## 支持的数据集

| 数据集 | 转换器文件 | 任务识别策略 | 状态 |
|--------|-----------|-------------|------|
| **TACO** | `taco_converter.py` | action_id | ✅ |
| **ARCTIC** | `arctic_converter.py` | object_id | ✅ |
| **DexYCB** | `dexybc_converter.py` | YCB物体ID | ✅ |
| **HOI4D** | `hoi4d_converter.py` | N{物体}_S{动作} | ✅ |
| **H2O** | `h2o_converter.py` | action_label | ✅ |
| **HOT3D_Aria** | `hot3d_converter.py` | sequence_id | ✅ |
| **EgoDex** | `egodex_converter.py` | 原始任务目录 | ✅ camera-v3 |
| **EgoVerse** | `egoverse_converter.py` | task_stratified_manifest.csv | ✅ camera-v3 |

---

## 核心功能

### BaseDatasetConverter

所有转换器的基类，提供：

1. **统一接口**
   - `identify_tasks()`: 识别任务并分组episodes
   - `load_episode_data()`: 加载单个episode数据
   - `convert_to_mano_d162()`: 转换为MANO-D162格式
   - `convert_dataset()`: 转换整个数据集

2. **LeRobot数据写入**
   - Parquet格式存储（observation.state, action等）
   - MP4视频编码（H.264, GOP=2）
   - 元数据生成（info.json, stats.json, episodes.jsonl）

3. **相机对齐**
   - 弱透视投影对齐
   - 统一到标准内参（fx=fy=224, cx=cy=112）

4. **数据增强支持**
   - 镜像、深度缩放、平面内旋转
   - 可在转换时或训练时应用

### WeakPerspectiveAligner

相机内参对齐器：

```python
from converter.camera_alignment import WeakPerspectiveAligner

aligner = WeakPerspectiveAligner(
    target_fx=224,
    target_fy=224,
    target_cx=112,
    target_cy=112,
    target_size=(224, 224)
)

aligned_img, aligned_mano = aligner.align(
    image, source_intrinsics, mano_data
)
```

### DataAugmentation

数据增强器：

```python
from converter.augmentation import DataAugmentation

augmentor = DataAugmentation()

# 镜像增强
aug_img, aug_mano = augmentor.mirror_augment(image, mano_data, bimanual=True)

# 深度缩放
aug_img, aug_mano = augmentor.depth_scale(image, mano_data)

# 平面内旋转
aug_img, aug_mano = augmentor.inplane_rotation(image, mano_data)

# 随机组合
aug_img, aug_mano = augmentor.apply_random_augmentation(image, mano_data)
```

---

## 使用方法

### 方式1: 使用批量脚本（推荐）

```bash
cd /path/to/workspace/Dex
bash scripts/run_conversion.sh
```

EgoDex 使用专用配置，输出到 `/data` 机械盘：

```bash
python -m dataset.converter.convert_all_datasets \
  --config configs/conversion/egodex_conversion.yaml
```

EgoVerse 使用下载器生成的固定 task manifest，并直接读取 Zarr v3：

```bash
python -m dataset.converter.convert_all_datasets \
  --config configs/conversion/egoverse_conversion.yaml
```

### 方式2: 使用Python脚本

```bash
# 转换所有数据集
python scripts/convert_all_datasets.py \
    --input_base_dir /path/to/workspace/data \
    --output_base_dir /path/to/workspace/data/processed_data_lerobot_v2 \
    --datasets all \
    --apply_camera_alignment

# 转换特定数据集
python scripts/convert_all_datasets.py \
    --input_base_dir /path/to/workspace/data \
    --output_base_dir /path/to/workspace/data/processed_data_lerobot_v2 \
    --datasets TACO ARCTIC \
    --apply_camera_alignment
```

### 方式3: 单独运行转换器

```bash
# TACO
python -m dataset.converter.taco_converter \
    --input_dir /path/to/workspace/data/TACO \
    --output_dir /path/to/workspace/data/processed_data_lerobot_v2/TACO \
    --apply_camera_alignment

# ARCTIC
python -m dataset.converter.arctic_converter \
    --input_dir /path/to/workspace/data/ARCTIC \
    --output_dir /path/to/workspace/data/processed_data_lerobot_v2/ARCTIC \
    --apply_camera_alignment
```

---

## 输出格式

### 任务级目录结构

```
processed_data_lerobot_v2/{dataset}/
├── task_grasp_cube/              # 任务目录
│   ├── meta/
│   │   ├── info.json              # 任务元信息
│   │   ├── stats.json             # 统计信息
│   │   └── episodes.jsonl         # Episode列表
│   ├── data/
│   │   └── chunk-000/
│   │       └── file-000.parquet   # MANO-D162数据
│   └── videos/
│       └── chunk-000/
│           └── observation.images.first_person/
│               └── file-000.mp4   # 视频数据
├── task_pour_water/
└── dataset_meta.json             # 数据集级元数据
```

### 数据特征

| 特征名 | 类型 | 形状 | 说明 |
|--------|------|------|------|
| `observation.state` | float32 | [324] | MANO-D162双手数据 |
| `observation.images.first_person` | video | [3, 224, 224] | 第一人称视觉 |
| `valid_mask` | float32 | [324] | 有效性掩码 |
| `action` | float32 | [324] | 下一帧的state |
| `episode_index` | int64 | - | Episode索引 |
| `frame_index` | int64 | - | 帧索引 |
| `timestamp` | float32 | - | 时间戳 |

---

## 扩展新数据集

如需添加新数据集转换器：

1. **继承BaseDatasetConverter**

```python
from .base_converter import BaseDatasetConverter

class MyDatasetConverter(BaseDatasetConverter):
    def identify_tasks(self) -> Dict[str, List[Dict]]:
        # 实现任务识别逻辑
        pass
    
    def load_episode_data(self, episode_info: Dict) -> Dict:
        # 实现数据加载逻辑
        pass
    
    def convert_to_mano_d162(self, mano_data: Dict) -> np.ndarray:
        # 实现MANO-D162转换逻辑
        pass
```

2. **实现三个抽象方法**
   - `identify_tasks()`: 扫描数据集，识别任务并分组episodes
   - `load_episode_data()`: 加载单个episode的图像、MANO数据、相机内参
   - `convert_to_mano_d162()`: 将原始MANO格式转换为MANO-D162

3. **调用基类的convert_dataset()**
   - 基类会自动处理任务级目录创建、数据写入、元数据生成

---

## 技术细节

### MANO-D162格式

单手162维：
```
θ (90维): 15个手指关节 × 6D Rotation
r_rot (6维): 手腕全局旋转（6D）
p_wrist (3维): absolute wrist position
j (63维): 21个 wrist-relative 关节3D位置
```

双手324维: `[left_162, right_162]`

### 6D Rotation转换

从Axis-Angle转换为6D Rotation：

```python
def axis_angle_to_6d(axis_angle):
    angle = np.linalg.norm(axis_angle)
    axis = axis_angle / angle
    
    # Rodrigues公式
    K = skew_symmetric(axis)
    R = I + sin(angle) * K + (1 - cos(angle)) * K^2
    
    # 取前两列
    rot_6d = [R[:, 0], R[:, 1]]
    return rot_6d
```

### MANO前向运动学

使用smplx库计算关节位置：

```python
import smplx

mano_layer = smplx.create(
    model_path=mano_model_path,
    model_type='mano',
    is_rhand=False
)

output = mano_layer(
    global_orient=global_orient,  # [B, 3]
    hand_pose=hand_pose,          # [B, 45]
    transl=transl                 # [B, 3]
)

joints = output.joints  # [B, 21, 3]
```

---

## 常见问题

### Q: 为什么需要相机对齐？

**A**: 不同数据集使用不同的相机内参，导致相同物体在图像中的大小不同。相机对齐统一到标准空间，消除这种差异。

### Q: 为什么3D数据不需要对齐？

**A**: 在弱透视假设下，物体深度Z不变，只是在像平面上的投影大小改变。模型会学习归一化视觉与物理深度之间的映射。

### Q: 数据增强应该在转换时还是训练时应用？

**A**: **推荐在训练时动态应用**。原因：
- 更灵活，可以随时调整增强策略
- 节省存储空间
- 每个epoch看到不同的增强样本

### Q: 如何处理缺失的手？

**A**: 使用valid_mask标记：
- 如果某只手缺失，对应的162维设为0
- valid_mask中对应位置设为0
- 训练时根据mask过滤损失

---

## 参考文档

- [数据格式规范](../docs/数据格式.md)
- [数据处理重构规范](../docs/DexterousMapping 数据处理重构规范.md)
- [数据转换使用指南](../docs/数据转换使用指南.md)
- [PRD文档](../docs/prd.md)

---

**版本**: v1.0  
**创建日期**: 2026-02-01
