"""
可视化脚本 - 将 UniMapGen 推理结果或标注数据叠加到卫星图像上进行可视化

支持两种可视化模式：
1. 推理结果可视化：叠加模型生成的地图向量到卫星图像
2. GT 标注可视化：展示原始标注数据

使用方法：
    python visualize_results.py --input result.json --output vis.png
    python visualize_results.py --annotation data/sample_0001.json --output gt_vis.png
    python visualize_results.py --annotation data/sample_0001.json --output gt_vis.png --compare result.json
"""

import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
from PIL import Image
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple


# 类别到颜色的映射
CATEGORY_COLORS = {
    "Curb": "#FF6B6B",          # 红色
    "Lane line": "#4ECDC4",     # 青色
    "Virtual Line": "#95E1D3",  # 浅青色
    "default": "#FFE66D",       # 黄色
}

# 线型对应的线型名称
LINE_TYPE_LABELS = {
    "solid line": "实线",
    "thick solid line": "粗实线",
    "dashed line": "虚线",
    "short dashed line": "短虚线",
    "others": "其他",
}

# 类别中文名
CATEGORY_NAMES_CN = {
    "Curb": "路缘石",
    "Lane line": "车道线",
    "Virtual Line": "虚拟线",
}


def load_json_data(json_path: str) -> Dict[str, Any]:
    """加载 JSON 数据"""
    with open(json_path, 'r') as f:
        return json.load(f)


def get_color_for_vector(vector: Dict[str, Any], alpha: int = 255) -> Tuple[int, int, int, int]:
    """根据向量类别获取颜色"""
    category = vector.get("category", "default")
    color_hex = CATEGORY_COLORS.get(category, CATEGORY_COLORS["default"])
    # 将 hex 转换为 RGB (0-255)
    r = int(color_hex[1:3], 16)
    g = int(color_hex[3:5], 16)
    b = int(color_hex[5:7], 16)
    return (r, g, b, alpha)


def create_synthetic_background(
    width: int = 4096,
    height: int = 4096,
    seed: int = 42
) -> np.ndarray:
    """创建合成的卫星图像风格背景"""
    np.random.seed(seed)
    
    # 创建基础噪声背景
    img = np.ones((height, width, 3), dtype=np.uint8) * 240
    
    # 添加道路区域（深灰色矩形）
    num_roads = np.random.randint(5, 15)
    for _ in range(num_roads):
        is_horizontal = np.random.random() > 0.5
        if is_horizontal:
            y = np.random.randint(0, height)
            thickness = np.random.randint(50, 200)
            img[max(0, y-thickness//2):min(height, y+thickness//2), :] = np.random.randint(80, 140, 3)
        else:
            x = np.random.randint(0, width)
            thickness = np.random.randint(50, 200)
            img[:, max(0, x-thickness//2):min(width, x+thickness//2), :] = np.random.randint(80, 140, 3)
    
    # 添加建筑区域（浅色矩形）
    num_buildings = np.random.randint(20, 50)
    for _ in range(num_buildings):
        x = np.random.randint(0, width - 100)
        y = np.random.randint(0, height - 100)
        w = np.random.randint(50, 200)
        h = np.random.randint(50, 200)
        color = np.random.randint(180, 240, 3)
        img[y:y+h, x:x+w] = color
    
    # 添加噪声
    noise = np.random.randint(-20, 20, (height, width, 3))
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # 添加纹理
    for i in range(0, height, 4):
        for j in range(0, width, 4):
            if np.random.random() > 0.95:
                img[i:i+2, j:j+2] = np.random.randint(200, 250, 3)
    
    return img


def draw_vectors_on_image(
    img: np.ndarray,
    vectors: List[Dict[str, Any]],
    linewidth: int = 2,
    point_radius: int = 3,
    alpha: float = 0.9,
    show_points: bool = False,
    show_labels: bool = True,
) -> np.ndarray:
    """在图像上绘制向量线"""
    # 创建 PIL 图像
    pil_img = Image.fromarray(img)
    
    # 创建透明叠加层
    overlay = Image.new('RGBA', pil_img.size, (0, 0, 0, 0))
    
    from PIL import ImageDraw
    draw = ImageDraw.Draw(overlay)
    
    # 按类别统计
    category_counts = {}
    
    for vector in vectors:
        points = vector.get("points", [])
        category = vector.get("category", "default")
        line_type = vector.get("line_type", "solid line")
        
        if len(points) < 2:
            continue
        
        # 统计
        if category not in category_counts:
            category_counts[category] = 0
        category_counts[category] += 1
        
        color = get_color_for_vector(vector, int(alpha * 255))
        for i in range(len(points) - 1):
            p1 = points[i]
            p2 = points[i + 1]
            draw.line(
                [(p1[0], p1[1]), (p2[0], p2[1])],
                fill=color,
                width=linewidth
            )
        
        # 绘制端点
        if show_points:
            for p in points:
                draw.ellipse(
                    [(p[0]-point_radius, p[1]-point_radius),
                     (p[0]+point_radius, p[1]+point_radius)],
                    fill=color
                )
    
    # 合并图像
    result = Image.alpha_composite(pil_img.convert('RGBA'), overlay)
    
    return np.array(result)


def visualize_single(
    data: Dict[str, Any],
    background_img: Optional[np.ndarray] = None,
    title: str = "Map Visualization",
    show_legend: bool = True,
    show_stats: bool = True,
    output_path: Optional[str] = None,
    linewidth: int = 2,
) -> np.ndarray:
    """可视化单个结果"""
    vectors = data.get("vectors", [])
    
    # 获取图像尺寸
    if background_img is not None:
        img = background_img.copy()
    else:
        # 计算边界框
        all_points = []
        for v in vectors:
            all_points.extend(v.get("points", []))
        
        if all_points:
            max_x = max(p[0] for p in all_points)
            max_y = max(p[1] for p in all_points)
            img_size = max(int(max_x * 1.1), int(max_y * 1.1), 4096)
        else:
            img_size = 4096
        
        img = create_synthetic_background(img_size, img_size)
    
    # 绘制向量
    result_img = draw_vectors_on_image(img, vectors, linewidth=linewidth)
    
    # 创建图表
    fig, ax = plt.subplots(1, 1, figsize=(16, 16), dpi=100)
    
    # 显示图像
    ax.imshow(result_img)
    
    # 设置标题
    ax.set_title(title, fontsize=16, fontweight='bold', pad=10)
    ax.axis('off')
    
    # 添加图例
    if show_legend:
        legend_patches = []
        for cat, color in CATEGORY_COLORS.items():
            if any(v.get("category") == cat for v in vectors):
                cat_name = CATEGORY_NAMES_CN.get(cat, cat)
                legend_patches.append(
                    mpatches.Patch(color=color, label=f'{cat_name} ({cat})')
                )
        
        if legend_patches:
            legend = ax.legend(
                handles=legend_patches,
                loc='upper right',
                fontsize=10,
                framealpha=0.9,
                edgecolor='gray'
            )
    
    # 添加统计信息
    if show_stats:
        # 统计各类别数量
        category_counts = {}
        line_type_counts = {}
        
        for v in vectors:
            cat = v.get("category", "unknown")
            lt = v.get("line_type", "unknown")
            
            category_counts[cat] = category_counts.get(cat, 0) + 1
            line_type_counts[lt] = line_type_counts.get(lt, 0) + 1
        
        stats_text = f"Total vectors: {len(vectors)}\n"
        for cat, count in sorted(category_counts.items()):
            cat_name = CATEGORY_NAMES_CN.get(cat, cat)
            stats_text += f"  {cat_name}: {count}\n"
        
        # 在左下角显示统计信息
        props = dict(boxstyle='round', facecolor='white', alpha=0.9)
        ax.text(
            0.02, 0.02, stats_text.strip(),
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment='bottom',
            bbox=props
        )
    
    plt.tight_layout()
    
    # 保存
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved visualization to: {output_path}")
    
    # 转换为 numpy 数组
    fig.canvas.draw()
    vis_array = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    vis_array = vis_array.reshape(fig.canvas.get_width_height()[::-1] + (4,))
    vis_array = vis_array[:, :, :3]  # 只保留 RGB，去除 alpha
    
    plt.close(fig)
    
    return vis_array


def visualize_comparison(
    gt_data: Dict[str, Any],
    pred_data: Dict[str, Any],
    background_img: Optional[np.ndarray] = None,
    title: str = "GT vs Prediction Comparison",
    output_path: Optional[str] = None,
) -> np.ndarray:
    """并排对比 GT 和预测结果"""
    vectors_gt = gt_data.get("vectors", [])
    vectors_pred = pred_data.get("vectors", [])
    
    # 获取图像尺寸
    if background_img is not None:
        img = background_img.copy()
    else:
        all_points = []
        for v in vectors_gt + vectors_pred:
            all_points.extend(v.get("points", []))
        
        if all_points:
            max_x = max(p[0] for p in all_points)
            max_y = max(p[1] for p in all_points)
            img_size = max(int(max_x * 1.1), int(max_y * 1.1), 4096)
        else:
            img_size = 4096
        
        img = create_synthetic_background(img_size, img_size)
    
    # 创建三列图像
    fig, axes = plt.subplots(1, 3, figsize=(24, 8), dpi=100)
    
    # GT
    axes[0].imshow(img)
    axes[0].set_title("Ground Truth", fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    for vector in vectors_gt:
        points = vector.get("points", [])
        color = get_color_for_vector(vector)
        for i in range(len(points) - 1):
            p1, p2 = points[i], points[i + 1]
            # 转换为 0-1 范围给 matplotlib 使用
            color_normalized = tuple(c/255.0 for c in color[:3])
            axes[0].plot([p1[0], p2[0]], [p1[1], p2[1]], 
                        color=color_normalized, linewidth=2, alpha=0.8)
    
    # Prediction
    axes[1].imshow(img)
    axes[1].set_title("Prediction", fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    for vector in vectors_pred:
        points = vector.get("points", [])
        color = get_color_for_vector(vector)
        for i in range(len(points) - 1):
            p1, p2 = points[i], points[i + 1]
            # 转换为 0-1 范围给 matplotlib 使用
            color_normalized = tuple(c/255.0 for c in color[:3])
            axes[1].plot([p1[0], p2[0]], [p1[1], p2[1]], 
                        color=color_normalized, linewidth=2, alpha=0.8)
    
    # Overlay
    axes[2].imshow(img)
    axes[2].set_title("Overlay", fontsize=14, fontweight='bold')
    axes[2].axis('off')
    
    for vector in vectors_gt:
        points = vector.get("points", [])
        for i in range(len(points) - 1):
            p1, p2 = points[i], points[i + 1]
            axes[2].plot([p1[0], p2[0]], [p1[1], p2[1]], 
                        color='blue', linewidth=2, alpha=0.5)
    
    for vector in vectors_pred:
        points = vector.get("points", [])
        for i in range(len(points) - 1):
            p1, p2 = points[i], points[i + 1]
            axes[2].plot([p1[0], p2[0]], [p1[1], p2[1]], 
                        color='red', linewidth=2, alpha=0.5)
    
    # 添加图例
    gt_patch = mpatches.Patch(color='blue', alpha=0.5, label='Ground Truth')
    pred_patch = mpatches.Patch(color='red', alpha=0.5, label='Prediction')
    axes[2].legend(handles=[gt_patch, pred_patch], loc='upper right')
    
    fig.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    # 保存
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved comparison visualization to: {output_path}")
    
    fig.canvas.draw()
    vis_array = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    vis_array = vis_array.reshape(fig.canvas.get_width_height()[::-1] + (4,))
    vis_array = vis_array[:, :, :3]  # 只保留 RGB
    
    plt.close(fig)
    
    return vis_array


def batch_visualize(
    annotation_dir: str,
    output_dir: str,
    image_dir: Optional[str] = None,
    num_samples: int = 10,
) -> None:
    """批量可视化标注数据"""
    os.makedirs(output_dir, exist_ok=True)
    
    annotation_files = sorted(Path(annotation_dir).glob("*.json"))[:num_samples]
    
    for ann_file in annotation_files:
        print(f"Processing: {ann_file.name}")
        
        # 加载标注
        data = load_json_data(str(ann_file))
        
        # 尝试加载对应图像
        img = None
        if image_dir:
            img_path = Path(image_dir) / ann_file.with_suffix('.png').name
            if img_path.exists():
                img = np.array(Image.open(str(img_path)).convert('RGB'))
        
        # 生成输出路径
        output_path = os.path.join(output_dir, f"vis_{ann_file.stem}.png")
        
        # 可视化
        visualize_single(
            data=data,
            background_img=img,
            title=f"Visualization: {ann_file.stem}",
            output_path=output_path,
        )


def main():
    parser = argparse.ArgumentParser(
        description="UniMapGen 结果可视化工具"
    )
    
    parser.add_argument("--input", "-i", type=str,
                       help="推理结果 JSON 文件路径")
    parser.add_argument("--annotation", "-a", type=str,
                       help="标注 JSON 文件路径 (用于 GT 可视化)")
    parser.add_argument("--compare", "-c", type=str,
                       help="对比文件路径 (与 --annotation 配合使用)")
    parser.add_argument("--image", type=str,
                       help="卫星图像文件路径 (PNG/JPG)")
    parser.add_argument("--output", "-o", type=str, default="visualization.png",
                       help="输出图像路径")
    parser.add_argument("--title", "-t", type=str, default="Map Visualization",
                       help="可视化标题")
    parser.add_argument("--linewidth", "-lw", type=int, default=2,
                       help="线条宽度")
    parser.add_argument("--batch", "-b", action="store_true",
                       help="批量模式")
    parser.add_argument("--batch_dir", type=str,
                       help="批量模式输入目录")
    parser.add_argument("--batch_output", type=str, default="./visualizations",
                       help="批量模式输出目录")
    parser.add_argument("--num_samples", type=int, default=10,
                       help="批量模式样本数量")
    
    args = parser.parse_args()
    
    if args.batch:
        if not args.batch_dir:
            print("Error: --batch_dir is required for batch mode")
            return
        batch_visualize(
            annotation_dir=args.batch_dir,
            output_dir=args.batch_output,
            num_samples=args.num_samples,
        )
        return
    
    # 单文件模式
    if args.input:
        data = load_json_data(args.input)
    elif args.annotation:
        data = load_json_data(args.annotation)
    else:
        print("Error: Please provide --input or --annotation")
        return
    
    # 加载背景图像
    img = None
    if args.image and os.path.exists(args.image):
        img = np.array(Image.open(args.image).convert('RGB'))
    
    # 对比模式
    if args.compare:
        compare_data = load_json_data(args.compare)
        visualize_comparison(
            gt_data=data,
            pred_data=compare_data,
            background_img=img,
            title=args.title,
            output_path=args.output,
        )
    else:
        # 单个可视化
        visualize_single(
            data=data,
            background_img=img,
            title=args.title,
            output_path=args.output,
            linewidth=args.linewidth,
        )
        
        # 显示图像
        print(f"\n可视化完成！输出文件: {args.output}")
        
        # 打印统计信息
        vectors = data.get("vectors", [])
        print(f"\n统计信息:")
        print(f"  - 总向量数量: {len(vectors)}")
        
        category_counts = {}
        for v in vectors:
            cat = v.get("category", "unknown")
            category_counts[cat] = category_counts.get(cat, 0) + 1
        
        for cat, count in sorted(category_counts.items()):
            cat_name = CATEGORY_NAMES_CN.get(cat, cat)
            print(f"  - {cat_name} ({cat}): {count}")


if __name__ == "__main__":
    main()
