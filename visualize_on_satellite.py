"""
可视化脚本 - 从卫星大图裁剪小块并叠加显示标注/推理结果

支持从合并的卫星图像中根据标注 key 裁剪对应区域，并与向量标注叠加显示

使用方法：
    python visualize_on_satellite.py --key "boston-seapot_0_1_sat.png"
"""

import argparse
import json
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path


# 类别到颜色的映射 (适配 OpenSatMap 原始格式)
CATEGORY_COLORS = {
    "Curb": "#FF6B6B",          # 红色
    "Lane line": "#4ECDC4",     # 青色
    "Virtual line": "#95E1D3",   # 浅青色 (小写 l)
    "default": "#FFE66D",         # 黄色
}

# 类别中文名
CATEGORY_NAMES_CN = {
    "Curb": "路缘石 (Curb)",
    "Lane line": "车道线 (Lane line)",
    "Virtual line": "虚拟线 (Virtual line)",
}

# 城市名映射到图像文件
CITY_IMAGE_MAP = {
    "boston-seapot": "merged_image-boston-seapot-4096.png",
    "singapore-hollandvillage": "merged_image-singapore-hollandvillage-4096.png",
    "singapore-onenorth": "merged_image-singapore-onenorth-4096.png",
    "singapore-queenstown": "merged_image-singapore-queenstown-4096.png",
}

# 图像尺寸
IMAGE_SIZE = 4096
PATCH_SIZE = 896


def get_patch_info(key: str) -> tuple:
    """从标注 key 获取补丁位置
    
    key 格式: boston-seapot_0_1_sat.png
    返回: (city, col, row)
    """
    import re
    match = re.match(r'^(.+)_(-?\d+)_(-?\d+)_sat\.png$', key)
    if match:
        city = match.group(1)
        col = int(match.group(2))
        row = int(match.group(3))
        return city, col, row
    
    # 备用方案
    parts = key.replace('_sat.png', '').split('_')
    city = '_'.join(parts[:-2])
    col = int(parts[-2])
    row = int(parts[-1])
    return city, col, row


def load_raw_annotations(annotation_path: str) -> dict:
    """加载原始标注 JSON"""
    with open(annotation_path, 'r') as f:
        return json.load(f)


def crop_patch_from_satellite(
    satellite_img: Image.Image,
    col: int,
    row: int,
    patch_size: int = 896
) -> np.ndarray:
    """从卫星图像裁剪补丁区域"""
    # 计算裁剪区域
    left = col * patch_size
    top = row * patch_size
    right = left + patch_size
    bottom = top + patch_size
    
    # 裁剪
    patch = satellite_img.crop((left, top, right, bottom))
    return np.array(patch)


def transform_lines_to_patch_coords(
    lines: list,
    col: int,
    row: int,
    patch_size: int = 896
) -> list:
    """将全局坐标系的线转换到补丁坐标
    
    OpenSatMap 数据中的坐标是相对于完整 4096x4096 图像的
    需要减去补丁的偏移量
    """
    transformed = []
    
    # 偏移量
    offset_x = col * patch_size
    offset_y = row * patch_size
    
    for line in lines:
        points = line.get("points", [])
        category = line.get("category", "Curb")
        line_type_str = line.get("line_type", "Solid")
        
        # 转换线型
        line_type = "solid line"
        if line_type_str == "Dashed":
            line_type = "dashed line"
        elif line_type_str == "Thick solid":
            line_type = "thick solid line"
        elif line_type_str == "Short dashed":
            line_type = "short dashed line"
        
        new_points = []
        for px, py in points:
            # 转换到补丁坐标系
            new_x = px - offset_x
            new_y = py - offset_y
            new_points.append([new_x, new_y])
        
        transformed.append({
            "points": new_points,
            "category": category,
            "line_type": line_type,
        })
    
    return transformed


def draw_vectors_on_image(
    img: np.ndarray,
    vectors: list,
    linewidth: int = 2,
    alpha: float = 0.9
) -> np.ndarray:
    """在图像上绘制向量线"""
    pil_img = Image.fromarray(img)
    overlay = Image.new('RGBA', pil_img.size, (0, 0, 0, 0))
    
    from PIL import ImageDraw
    draw = ImageDraw.Draw(overlay)
    
    for vector in vectors:
        points = vector.get("points", [])
        category = vector.get("category", "Curb")
        
        if len(points) < 2:
            continue
        
        # 获取颜色
        color_hex = CATEGORY_COLORS.get(category, CATEGORY_COLORS["default"])
        r = int(color_hex[1:3], 16)
        g = int(color_hex[3:5], 16)
        b = int(color_hex[5:7], 16)
        color = (r, g, b, int(alpha * 255))
        
        # 绘制线段
        for i in range(len(points) - 1):
            p1 = points[i]
            p2 = points[i + 1]
            draw.line(
                [(p1[0], p1[1]), (p2[0], p2[1])],
                fill=color,
                width=linewidth
            )
    
    # 合并
    result = Image.alpha_composite(pil_img.convert('RGBA'), overlay)
    return np.array(result)


def visualize_patch(
    satellite_img: Image.Image,
    vectors: list,
    col: int,
    row: int,
    city: str,
    output_path: str = None,
    show_legend: bool = True,
    linewidth: int = 2,
) -> np.ndarray:
    """可视化单个补丁"""
    # 裁剪补丁
    patch = crop_patch_from_satellite(satellite_img, col, row, PATCH_SIZE)
    
    # 转换坐标
    patch_vectors = transform_lines_to_patch_coords(vectors, col, row, PATCH_SIZE)
    
    # 过滤掉补丁范围外的向量
    valid_vectors = []
    for v in patch_vectors:
        # 检查向量是否在补丁范围内
        points = v.get("points", [])
        if not points:
            continue
        
        # 检查至少有一个点在有效范围内
        has_valid_point = any(
            0 <= p[0] <= PATCH_SIZE and 0 <= p[1] <= PATCH_SIZE
            for p in points
        )
        if has_valid_point:
            # 裁剪点到补丁范围内
            clipped_points = [
                [max(0, min(PATCH_SIZE, p[0])), max(0, min(PATCH_SIZE, p[1]))]
                for p in points
            ]
            v["points"] = clipped_points
            valid_vectors.append(v)
    
    # 绘制向量
    result = draw_vectors_on_image(patch, valid_vectors, linewidth=linewidth)
    
    # 创建图表
    fig, ax = plt.subplots(1, 1, figsize=(12, 12), dpi=100)
    ax.imshow(result)
    ax.set_title(f"{city} - Patch ({col}, {row})", fontsize=14, fontweight='bold')
    ax.axis('off')
    
    # 添加图例
    if show_legend:
        legend_patches = []
        for cat, color in CATEGORY_COLORS.items():
            if cat == "default":
                continue
            if any(v.get("category") == cat for v in valid_vectors):
                legend_patches.append(
                    mpatches.Patch(color=color, label=CATEGORY_NAMES_CN.get(cat, cat))
                )
        if legend_patches:
            ax.legend(handles=legend_patches, loc='upper right', fontsize=10)
    
    # 添加统计
    stats_text = f"Total vectors: {len(valid_vectors)}\n"
    category_counts = {}
    for v in valid_vectors:
        cat = v.get("category", "unknown")
        category_counts[cat] = category_counts.get(cat, 0) + 1
    for cat, count in sorted(category_counts.items()):
        stats_text += f"  {CATEGORY_NAMES_CN.get(cat, cat)}: {count}\n"
    
    props = dict(boxstyle='round', facecolor='white', alpha=0.9)
    ax.text(0.02, 0.02, stats_text.strip(), transform=ax.transAxes,
            fontsize=9, verticalalignment='bottom', bbox=props)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved: {output_path}")
    
    fig.canvas.draw()
    vis_array = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    vis_array = vis_array.reshape(fig.canvas.get_width_height()[::-1] + (4,))
    vis_array = vis_array[:, :, :3]
    
    plt.close(fig)
    return vis_array


def list_available_samples(annotation_file: str, city: str = None):
    """列出可用的样本"""
    annotations = load_raw_annotations(annotation_file)
    
    print("Available samples:")
    for key in sorted(annotations.keys()):
        if city is None or city in key:
            city_name, col, row = get_patch_info(key)
            lines = annotations[key].get("lines", [])
            print(f"  {key}: {len(lines)} lines")


def main():
    parser = argparse.ArgumentParser(description="从卫星图像裁剪并叠加显示标注")
    
    parser.add_argument("--key", "-k", type=str,
                       help="标注 key，如 boston-seapot_0_1_sat.png")
    parser.add_argument("--annotation_file", type=str,
                       default="/home/lenovo/project/data/OpenSatMap/annotrainval20.json",
                       help="标注文件路径")
    parser.add_argument("--output", "-o", type=str, default="patch_vis.png",
                       help="输出路径")
    parser.add_argument("--city", type=str,
                       help="城市名称 (如果 key 中没有)")
    parser.add_argument("--linewidth", "-lw", type=int, default=2,
                       help="线条宽度")
    parser.add_argument("--list", "-l", action="store_true",
                       help="列出所有可用的样本")
    parser.add_argument("--show_city", type=str,
                       help="列出指定城市的样本")
    
    args = parser.parse_args()
    
    if args.list:
        list_available_samples(args.annotation_file)
        return
    
    if args.show_city:
        list_available_samples(args.annotation_file, args.show_city)
        return
    
    if not args.key:
        print("Error: Please provide --key or use --list to see available samples")
        return
    
    # 解析 key
    key = args.key
    city, col, row = get_patch_info(key)
    
    # 加载标注
    print("Loading annotations...")
    annotations = load_raw_annotations(args.annotation_file)
    
    # 获取线数据
    if key not in annotations:
        print(f"Error: Key '{key}' not found in annotations")
        similar = [k for k in annotations.keys() if city.replace('-', '') in k.replace('-', '').replace('_', '')]
        print(f"Similar keys: {similar[:5]}")
        return
    
    data = annotations[key]
    lines = data.get("lines", [])
    
    print(f"Found {len(lines)} lines in {key}")
    
    # 加载卫星图像
    if city not in CITY_IMAGE_MAP:
        print(f"Error: City '{city}' not found. Available cities:")
        for c in CITY_IMAGE_MAP.keys():
            print(f"  - {c}")
        return
    
    img_path = os.path.join("/home/lenovo/project/data/OpenSatMap", CITY_IMAGE_MAP[city])
    print(f"Loading satellite image: {img_path}")
    
    # 设置 PIL 最大像素限制
    Image.MAX_IMAGE_PIXELS = None
    satellite_img = Image.open(img_path).convert("RGB")
    
    # 可视化
    print(f"Visualizing: {key} (col={col}, row={row})")
    
    visualize_patch(
        satellite_img=satellite_img,
        vectors=lines,
        col=col,
        row=row,
        city=city,
        output_path=args.output,
        linewidth=args.linewidth,
    )
    
    print(f"\nDone! Output: {args.output}")


if __name__ == "__main__":
    import matplotlib
    matplotlib.use('Agg')  # 使用非交互式后端
    main()
