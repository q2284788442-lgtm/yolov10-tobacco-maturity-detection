import os
import numpy as np
from PIL import Image
from collections import defaultdict

def process_image(image_path, target_size=640):
    """处理图片并生成对应的标注信息"""
    img = Image.open(image_path)
    original_width, original_height = img.size
    
    # 计算缩放比例
    ratio = min(target_size / original_width, target_size / original_height)
    new_width = int(original_width * ratio)
    new_height = int(original_height * ratio)
    
    # 缩放图像
    img_resized = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    # 创建灰色背景
    new_img = Image.new('RGB', (target_size, target_size), (128, 128, 128))
    x_offset = (target_size - new_width) // 2
    y_offset = (target_size - new_height) // 2
    new_img.paste(img_resized, (x_offset, y_offset))
    
    # 计算标注框（YOLO格式）
    x_center = (x_offset + new_width / 2) / target_size
    y_center = (y_offset + new_height / 2) / target_size
    width = new_width / target_size
    height = new_height / target_size
    
    return new_img, (x_center, y_center, width, height)

# 配置路径
original_data_dir = r"G:\AI\yolov10-main\dataself"
target_dir = "test"
class_folders = ['ChengShu', 'JiaShu', 'QianShu', 'ShangShu']  # 修正后的类别列表

# 创建目标目录结构
for split in ['train', 'val', 'test']:
    os.makedirs(os.path.join(target_dir, split, 'images'), exist_ok=True)
    os.makedirs(os.path.join(target_dir, split, 'labels'), exist_ok=True)

# 创建类别映射
class_to_id = {cls: idx for idx, cls in enumerate(class_folders)}

# 收集文件路径（带验证）
cls_files = defaultdict(list)
for cls in class_folders:
    cls_dir = os.path.join(original_data_dir, cls)
    if not os.path.exists(cls_dir):
        print(f"警告：{cls} 目录不存在，已跳过")
        continue
    
    for file in os.listdir(cls_dir):
        if file.lower().endswith('.png'):
            file_path = os.path.join(cls_dir, file)
            cls_files[cls].append(file_path)
    print(f"{cls} 类找到 {len(cls_files[cls])} 张图片")

# 分层抽样
split_data = defaultdict(list)
counts = defaultdict(lambda: defaultdict(int))
np.random.seed(42)  # 固定随机种子

for cls, files in cls_files.items():
    if len(files) == 0:
        print(f"警告：{cls} 类无有效图片，已跳过")
        continue
    
    np.random.shuffle(files)
    total = len(files)
    n_train = int(total * 0.7)
    n_val = int(total * 0.2)
    n_test = total - n_train - n_val
    
    splits = {
        'train': files[:n_train],
        'val': files[n_train:n_train+n_val],
        'test': files[n_train+n_val:]
    }
    
    for split_name, split_files in splits.items():
        split_data[split_name].extend(split_files)
        counts[split_name][cls] += len(split_files)

# 处理并保存数据（带进度显示）
for split_name in ['train', 'val', 'test']:
    split_dir = os.path.join(target_dir, split_name)
    print(f"\n正在处理 {split_name} 集 ({len(split_data[split_name])} 张图片)")
    
    for idx, file_path in enumerate(split_data[split_name], 1):
        try:
            # 获取类别信息
            cls = os.path.basename(os.path.dirname(file_path))
            class_id = class_to_id[cls]
            
            # 处理图像
            img, (x, y, w, h) = process_image(file_path)
            
            # 生成唯一文件名
            base_name = os.path.basename(file_path)
            new_name = f"{cls}_{base_name}"
            
            # 保存路径
            img_path = os.path.join(split_dir, 'images', new_name)
            label_path = os.path.join(split_dir, 'labels', 
                                   os.path.splitext(new_name)[0] + '.txt')
            
            # 保存文件
            img.save(img_path)
            with open(label_path, 'w') as f:
                f.write(f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
            
            # 进度显示
            if idx % 100 == 0 or idx == len(split_data[split_name]):
                print(f"进度：{idx}/{len(split_data[split_name])} ({idx/len(split_data[split_name]):.1%})")
        except Exception as e:
            print(f"处理失败：{file_path} - {str(e)}")

# 打印统计报告
print("\n\n数据集统计报告")
print("=" * 50)
for split in ['train', 'val', 'test']:
    print(f"\n{split.upper()} 集")
    print("-" * 40)
    total = sum(counts[split].values())
    print(f"总样本数: {total}")
    
    for cls in class_folders:
        count = counts[split].get(cls, 0)
        print(f"{cls.ljust(10)}: {count} 张 (占比：{count/total:.1%})")
    
    print("=" * 50)

print("\n目录结构验证：")
for split in ['train', 'val', 'test']:
    img_dir = os.path.join(target_dir, split, 'images')
    lab_dir = os.path.join(target_dir, split, 'labels')
    print(f"{split.ljust(6)}: 图片数 - {len(os.listdir(img_dir))} | 标签数 - {len(os.listdir(lab_dir))}")

print("\n处理完成！请检查以下目录：")
print(os.path.abspath(target_dir))