# UniMapGen-repo

## UniMapGen: A Generative Framework for Large-Scale Map Construction from Multi-modal Data

**论文 (Paper):** [arXiv:2509.22262](https://arxiv.org/abs/2509.22262)

> This is a PyTorch reimplementation of UniMapGen, a multi-modal large language model (MLLM) framework for generating vectorized HD maps from satellite imagery and ground-level perspective views.

---

## 目录 (Table of Contents)

- [项目概述](#项目概述)
- [项目结构](#项目结构)
- [环境安装](#环境安装)
- [数据集说明](#数据集说明)
- [快速开始](#快速开始)
- [模型架构](#模型架构)
- [核心模块详解](#核心模块详解)
- [使用示例](#使用示例)
- [可视化工具](#可视化工具)
- [论文引用](#论文引用)
- [许可证](#许可证)

---

## 项目概述

UniMapGen 是一个基于多模态大语言模型 (MLLM) 的矢量化高精地图生成框架，能够从以下多种数据源生成道路地图：

- **BEV 图像** (卫星俯视图)
- **PV 帧** (地面视角图像)
- **文本提示** (自然语言指令)
- **先前状态地图** (历史地图信息)

### 核心创新点

1. **离散序列表示** - 将车道拓扑转换为离散 token 序列
2. **多模态融合** - 融合卫星图、地面视角、文本和先前状态
3. **迭代状态更新** - 支持大规模地图的增量式构建
4. **等距采样** - 自适应分配沿线点的数量

---

## 项目结构

```
UniMapGen_repo/
├── README.md                    # 项目文档
├── requirements.txt             # Python 依赖
├── config.yaml                  # 超参数配置
├── reproduce.sh                 # 一键复现脚本
├── env_setup.sh                 # 环境激活脚本
├── ds_config.json               # DeepSpeed 配置

├── 数据类型模块/
│   ├── data_types.py           # VectorLine, MapState, MultiModalInput, GenerationMode
│   └── map_serialization.py    # 地图序列化、等距采样

├── 编码器模块/
│   ├── bev_encoder.py          # BEV 编码器 (Dinov2-ViT)
│   └── pv_encoder.py           # PV 编码器 (3D Conv + Qwen2-VL-ViT)

├── 模型核心/
│   ├── unimapgen_model.py      # UniMapGen 主模型
│   └── vector_tokenizer.py     # 矢量 Tokenizer/Detokenizer

├── 训练与评估/
│   ├── dataset_loader.py       # OpenSatMap20 数据集加载器
│   ├── trainer.py              # 训练循环 (DeepSpeed + BF16)
│   └── evaluation.py           # 评测指标 (mIoU, Mask AP, Chamfer AP)

├── 脚本/
│   ├── main.py                 # CLI: train/eval/inference/demo
│   ├── data_prep.py            # 数据预处理
│   └── visualize_results.py    # 推理结果可视化
│   └── visualize_on_satellite.py # 卫星图叠加可视化

└── 可视化结果/
    ├── vis_sample_*.png        # 标注数据可视化示例
    └── vis_on_satellite_*.png  # 卫星图叠加可视化示例
```

---

## 环境安装

### 方式一：一键复现

```bash
# 克隆仓库
git clone https://github.com/WHU-SCC-ROBOT-COMPASS/UniMapGen-repo.git
cd UniMapGen-repo

# 运行复现脚本
bash reproduce.sh
```

### 方式二：手动安装

```bash
# 1. 创建 conda 环境
conda create --prefix ./env python=3.10 -y
conda activate ./env

# 2. 安装 PyTorch (CUDA)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 3. 安装项目依赖
pip install transformers accelerate numpy pillow opencv-python-headless \
    scipy scikit-learn pyyaml tqdm einops timm deepspeed

# 4. 验证安装
python main.py demo
```

### 依赖列表

```
torch>=2.0.0
transformers>=4.46.3
accelerate>=0.20.0
deepspeed>=0.10.0
numpy>=1.21.0
pillow>=9.0.0
opencv-python>=4.7.0
scipy>=1.10.0
scikit-learn>=1.0.0
pyyaml>=6.0
tqdm>=4.62.0
einops>=0.7.0
timm>=0.9.0
```

---

## 数据集说明

### OpenSatMap20 数据集

该模型使用 **OpenSatMap20** 数据集，包含：

- **训练集**: 1180 张图像
- **验证集**: 393 张图像
- **图像尺寸**: 4096 × 4096 像素

数据集包含以下城市区域：
- Boston Seapot
- Singapore Holland Village
- Singapore One North
- Singapore Queenstown
- Miami
- 等

### 数据格式

标注数据为 JSON 格式，包含以下字段：

```json
{
    "image_width": 4096,
    "image_height": 4096,
    "lines": [
        {
            "category": "Curb",           // 路缘石
            "line_type": "Solid",          // 线型
            "points": [[x1, y1], [x2, y2], ...],
            "color": "White",
            "occlusion": "No",
            "clearness": "Clear"
        },
        {
            "category": "Lane line",       // 车道线
            "line_type": "Dashed",
            "points": [[x1, y1], ...]
        },
        {
            "category": "Virtual line",     // 虚拟线
            "line_type": "None",
            "points": [[x1, y1], ...]
        }
    ]
}
```

### 类别说明

| 类别 | 英文 | 中文 |
|------|------|------|
| Curb | Lane boundary | 路缘石/车道边界 |
| Lane line | Lane marking | 车道线 |
| Virtual line | Topology connection | 虚拟线/拓扑连接 |

### 数据目录结构

```
data/
└── OpenSatMap/
    ├── merged_image-boston-seapot-4096.png
    ├── merged_image-singapore-hollandvillage-4096.png
    ├── merged_image-singapore-onenorth-4096.png
    ├── merged_image-singapore-queenstown-4096.png
    ├── annotrainval20.json          # 完整标注
    └── annotrainval19.json          # 旧版本标注

data/
└── OpenSatMap_prepared/             # 预处理后的数据
    ├── images_train/
    ├── annotations_train/
    ├── images_val/
    └── annotations_val/
```

---

## 快速开始

### 1. Demo 模式 (无需训练)

```bash
python main.py demo
```

### 2. 训练模型

```bash
# 单 GPU 训练
python main.py train \
    --data_root ./data \
    --output_dir ./outputs \
    --batch_size 32 \
    --epochs 6 \
    --lr 2e-5 \
    --patch_size 896

# 多 GPU DeepSpeed 训练
deepspeed main.py train \
    --data_root ./data \
    --output_dir ./outputs \
    --deepspeed_config ds_config.json
```

### 3. 模型评估

```bash
python main.py eval \
    --checkpoint ./outputs/best_checkpoint.pt \
    --data_root ./data \
    --split val
```

### 4. 推理预测

```bash
# 仅使用 BEV 卫星图
python main.py inference \
    --checkpoint ./outputs/best_checkpoint.pt \
    --image path/to/satellite_image.png \
    --output output_map.json \
    --use_bev

# 使用 BEV + PV 地面视角
python main.py inference \
    --checkpoint ./outputs/best_checkpoint.pt \
    --image path/to/satellite_image.png \
    --use_bev --use_pv \
    --output output_map.json

# 文本提示模式
python main.py inference \
    --checkpoint ./outputs/best_checkpoint.pt \
    --image path/to/satellite_image.png \
    --use_bev --use_text \
    --text_prompt "Please construct the road map" \
    --output output_map.json
```

---

## 模型架构

### 整体架构

```
Multi-modal Input
    ├── BEV Image (Satellite) → ViT-Large-14 (Dinov2) Encoder
    ├── PV Frames (Ground-level) → 3D Conv + Qwen2-VL-ViT Encoder
    ├── Text Prompt → Token Embedding
    └── Previous-state Map → Vector Tokenizer
                ↓
        Qwen2.5-1.5B (LLM Backbone)
                ↓
        Vector Detokenizer → Vectorized HD Map Output
```

### 核心组件

#### 1. BEV 编码器 (Dinov2-ViT)

- **输入**: 896×896 卫星图像 patch
- **骨干网络**: ViT-Large-14 (Dinov2)
- **输出**: 视觉特征序列

#### 2. PV 编码器

- **输入**: 地面视角图像序列
- **骨干网络**: 3D 卷积 + Qwen2-VL-ViT
- **输出**: 多帧时空特征

#### 3. 矢量 Tokenizer

将地图向量转换为 LLM 可处理的 token 序列：

```json
{points:[[x1,y1],[x2,y2],...],category:Lane line,line_type:solid line}
{points:[[x1,y1],...],category:Curb,line_type:dashed line,...}
```

#### 4. LLM 骨干

- **模型**: Qwen2.5-1.5B
- **功能**: 多模态特征融合 + 自回归生成
- **上下文长度**: 32768 tokens

#### 5. 矢量 Detokenizer

将 LLM 输出转换为地图向量数据。

---

## 核心模块详解

### 地图序列化 (map_serialization.py)

#### 等距采样算法

论文提出的等距采样方法可以自适应地在线上分配采样点：

```python
# 采样距离: 6 米
sampling_distance = 6.0

# 算法流程：
# 1. 计算折线总长度
# 2. 根据长度计算采样点数量
num_samples = ceil(total_length / sampling_distance)
# 3. 沿折线均匀分布采样点
```

**优势**: 长线段获得更多点，短线段避免过采样。

#### 序列化格式

```json
{points:[[x1,y1],[x2,y2],...],category:Lane line,line_type:solid line,start_type:start,end_type:end}
```

### 数据类型 (data_types.py)

```python
@dataclass
class VectorLine:
    """地图中的矢量化线段"""
    points: List[Tuple[float, float]]  # 2D 点坐标
    category: str  # 类别: Curb, Lane line, Virtual Line
    line_type: str  # 线型: solid line, dashed line, etc.
    start_type: str  # 起点类型: start, end, cut
    end_type: str  # 终点类型: start, end, cut
    occlusion_level: float  # 遮挡程度 0.0-1.0

@dataclass
class MapState:
    """地图状态，包含多个矢量线"""
    vectors: List[VectorLine]
    state_id: int  # 状态索引

@dataclass
class GenerationMode:
    """生成模式配置"""
    use_bev: bool = True
    use_pv: bool = False
    use_text: bool = False
    use_prev_map: bool = False
```

### 评测指标 (evaluation.py)

| 指标 | 描述 | 应用场景 |
|------|------|----------|
| **mIoU** | 语义级：各类别的平均交并比 | 整体质量评估 |
| **Mask AP** | 实例级：基于 IoU mask 的平均精度 | 实例分割 |
| **Chamfer AP** | 实例级：基于 Chamfer 距离的平均精度 | 几何准确性 |

**Chamfer 距离阈值**: 0.9m, 1.5m, 3.0m, 4.5m

---

## 使用示例

### 示例 1: 加载和处理数据

```python
from dataset_loader import OpenSatMapDataset
from data_types import VectorLine, MapState

# 创建数据集
dataset = OpenSatMapDataset(
    data_root="./data",
    split="train",
    patch_size=896,
)

# 获取样本
sample = dataset[0]
image = sample["image"]  # 卫星图像
vectors = sample["vectors_list"]  # 矢量线列表
```

### 示例 2: 序列化地图

```python
from map_serialization import MapSerializer, create_serialized_sequence

serializer = MapSerializer(sampling_distance=6.0)

# 序列化
serialized = create_serialized_sequence(vectors, sampling_distance=6.0)

# 反序列化
deserialized = serializer.deserialize_map(serialized)
```

### 示例 3: 自定义推理

```python
from unimapgen_model import UniMapGen, UniMapGenConfig, create_unimapgen
from data_types import GenerationMode
import torch

# 加载模型
config = UniMapGenConfig()
model = create_unimapgen(config)
checkpoint = torch.load("checkpoint.pt")
model.load_state_dict(checkpoint["model_state_dict"])

# 推理
mode = GenerationMode(use_bev=True, use_pv=False, use_text=False)
result = model.generate(
    mode=mode,
    bev_images=image_tensor,
)
```

---

## 可视化工具

### 推理结果可视化

```bash
# 可视化单个结果
python visualize_results.py \
    --input result.json \
    --output output_vis.png

# 可视化标注数据
python visualize_results.py \
    --annotation data/sample_0001.json \
    --output gt_vis.png

# GT 与预测对比
python visualize_results.py \
    --annotation gt.json \
    --compare pred.json \
    --output comparison.png

# 批量可视化
python visualize_results.py \
    --batch \
    --batch_dir ./annotations_val \
    --batch_output ./vis_output \
    --num_samples 10
```

### 卫星图叠加可视化

```bash
# 可视化 Boston 区域
python visualize_on_satellite.py \
    --key "boston-seapot_0_1_sat.png" \
    --output vis_boston.png

# 可视化 Singapore 区域
python visualize_on_satellite.py \
    --key "singapore-onenorth_0_0_sat.png" \
    --output vis_singapore.png

# 列出可用样本
python visualize_on_satellite.py --list
```

### 颜色编码

| 颜色 | 类别 | 说明 |
|------|------|------|
| 🔴 红色 | Curb | 路缘石/车道边界 |
| 🔵 青色 | Lane line | 车道线 |
| 🟢 浅青色 | Virtual Line | 虚拟线/拓扑连接 |

### 可视化结果示例

以下是生成的卫星图叠加可视化示例：

- **Boston Seapot (col=0, row=1)**: 44 条向量
- **Boston Seapot (col=-2, row=-2)**: 169 条向量
- **Singapore One North**: 215 条向量

---

## 训练配置

### 超参数

| 参数 | 值 | 说明 |
|------|-----|------|
| Batch size | 32 | 批次大小 |
| Learning rate | 2e-5 | 学习率 |
| Weight decay | 0.1 | 权重衰减 |
| Warmup steps | 100 | 预热步数 |
| Max grad norm | 1.0 | 梯度裁剪 |
| Epochs | 6 | 训练轮数 |
| Patch size | 896 | 图像块大小 |
| Sampling distance | 6m | 等距采样距离 |
| Precision | BF16 | 混合精度 |

### 模型规模

| 组件 | 参数量 |
|------|--------|
| LLM backbone (Qwen2.5-1.5B) | ~1.5B |
| BEV encoder (Dinov2-ViT-L) | ~300M |
| PV encoder | ~500M |
| 其他 | ~850M |
| **总计** | **~3.15B** |

---

## 推理输出格式

模型输出的 JSON 格式：

```json
[
    {
        "points": [[2929.1, 3721.2], [2981.2, 3609.8], ...],
        "category": "Curb",
        "line_type": "others",
        "start_type": "start",
        "end_type": "end",
        "occlusion_level": 0.0
    },
    {
        "points": [[1844.1, 4095.0], [1933.4, 3909.5], ...],
        "category": "Lane line",
        "line_type": "solid line",
        "start_type": "start",
        "end_type": "end"
    }
]
```

---

## 常见问题

### Q1: 训练需要多少 GPU 显存？

使用 DeepSpeed + BF16 混合精度：
- **单卡 24GB**: 可训练约 3B 参数模型
- **推荐配置**: 2×A100 (80GB) 或更高

### Q2: 如何处理大图像？

OpenSatMap20 图像尺寸为 4096×4096，模型使用 896×896 的 patch 进行处理：
- 滑动窗口裁剪，stride=664 或 544
- 支持重叠和倾斜裁剪增强

### Q3: 支持哪些预训练模型？

- **LLM**: Qwen2.5-1.5B
- **BEV Encoder**: Dinov2-ViT-L/14
- **PV Encoder**: Qwen2-VL-ViT

---

## 论文引用

```bibtex
@article{unimapgen2025,
    title={UniMapGen: A Generative Framework for Large-Scale Map Construction from Multi-modal Data},
    author={},
    journal={arXiv preprint arXiv:2509.22262},
    year={2025},
    url={https://arxiv.org/abs/2509.22262}
}
```

---

## 许可证

Based on the original UniMapGen paper. This is a reimplementation from the paper description.

---

## 致谢

- 感谢 UniMapGen 论文作者
- 使用了 [OpenSatMap](https://github.com/) 数据集
- 模型基于 [Qwen2.5](https://github.com/QwenLM) 和 [Dinov2](https://github.com/facebookresearch/dinov2)
