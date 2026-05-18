import os
import sys
import traceback
from ultralytics import YOLO # 或者 YOLOv10
from multiprocessing import freeze_support

# --- 主程序入口保护 ---
if __name__ == '__main__':
    freeze_support()

    # --- 1. 配置核心路径 ---
    # 使用官方预训练权重作为起点
    pretrained_weights = r'G:\AI\yolov10-main\yolov10s.pt'
    # --- 数据配置文件，指向新生成的合成数据集的 YAML ---
    data_yaml_path = r'G:\AI\yolov10-main\ultralytics\cfg\datasets\data_final_balanced.yaml' # <--- 使用生成的 YAML 文件

    print("--- 开始训练脚本 (使用合成纯色数据集) ---")
    print("步骤 1: 检查配置文件路径...")

    # 检查文件是否存在
    if not os.path.exists(pretrained_weights):
        print(f"!! 错误：预训练权重文件未找到 !! 路径: {pretrained_weights}")
        sys.exit(1)
    if not os.path.exists(data_yaml_path):
        print(f"!! 错误：合成数据集的 YAML 文件未找到 !! 路径: {data_yaml_path}")
        print("!! 请确保你已经成功运行了生成数据集的脚本 !!")
        sys.exit(1)

    print(f"  [✓] 预训练权重: {pretrained_weights}")
    print(f"  [✓] 数据配置文件: {data_yaml_path}")
    print("!! 将使用合成的纯色图片数据集进行训练 !!\n")

    # --- 2. 定义训练参数 ---
    print("步骤 2: 设置训练参数...")
    # 对于简单任务，不需要太多 epoch，早停会很快生效
    epochs = 50            # 设置一个中等轮数，让早停决定何时停止
    batch_size = 32        # 可以尝试稍大的 batch size，因为图片简单
    img_size = 640         # 与数据集图片尺寸一致
    device = 0             # GPU 设备 ID
    project_name = 'Synthetic_Color_Training' # 新项目名
    experiment_name = 'yolov10m_color_run1'   # 新实验名
    workers = 8            # 数据加载进程数
    patience = 10          # 早停耐心值可以设置得很短，因为性能会很快饱和

    print(f"  - 最大训练轮数: {epochs}")
    print(f"  - 批次大小: {batch_size}")
    print(f"  - 图像尺寸: {img_size}")
    print(f"  - 设备: {device}")
    print(f"  - 早停耐心值: {patience}")
    print(f"  - 结果将保存在: {os.path.join(project_name, experiment_name)}\n")


    # --- 3. 数据增强参数 (对于纯色分类任务，可以非常少甚至不用) ---
    print("步骤 3: 定义数据增强参数 (使用非常有限的增强)...")
    augmentation_params = {
        # 颜色变换完全禁用，因为颜色是唯一特征
        'hsv_h': 0.0, 'hsv_s': 0.0, 'hsv_v': 0.0,
        # 几何变换也基本不需要，但可以保留轻微的以防万一
        'degrees': 0.0, 'translate': 0.0, 'scale': 0.0, # 禁用几何变换
        'shear': 0.0, 'perspective': 0.0,
        'flipud': 0.0, 'fliplr': 0.0, # 禁用翻转
        'bgr': 0.0,
        'mosaic': 0.0, 'mixup': 0.0, 'copy_paste': 0.0 # 复杂增强禁用
    }
    print("  使用的数据增强配置 (已最小化):")
    for key, value in augmentation_params.items():
        print(f"    - {key}: {value}")
    print("")

    # --- 定义优化器和学习率 (可以使用默认或略微调整) ---
    print("步骤 3.5: 定义优化器和学习率...")
    optimizer_choice = 'AdamW'
    initial_lr = 0.001        # 使用一个常见的初始学习率
    final_lr_ratio = 0.01
    print(f"  - Optimizer: {optimizer_choice}")
    print(f"  - Initial Learning Rate (lr0): {initial_lr}")
    print(f"  - Final Learning Rate Ratio (lrf): {final_lr_ratio}\n")

    # --- 4. 初始化模型 ---
    print("步骤 4: 初始化 YOLOv10-M 模型...")
    try:
        # 使用官方预训练权重初始化，它会根据 data.yaml 的 nc 自动调整分类头
        model = YOLO(pretrained_weights)
        print("  [✓] 模型初始化成功。\n")
    except Exception as e:
        print(f"!! 错误：初始化模型时发生异常 !!")
        print(f"错误类型: {type(e).__name__}")
        print(f"错误信息: {e}")
        traceback.print_exc()
        sys.exit(1)

    # --- 5. 开始训练 ---
    print("步骤 5: 开始在合成数据集上训练...")
    print("(这个任务很简单，训练应该很快完成或早停...)\n")
    try:
        results = model.train(
            data=data_yaml_path,            # 指向合成数据集的 data.yaml
            epochs=epochs,
            batch=batch_size,
            imgsz=img_size,
            device=device,
            project=project_name,
            name=experiment_name,
            workers=workers,
            exist_ok=False,
            pretrained=pretrained_weights,
            resume=False,
            patience=patience,            # 设置较短的早停耐心值

            optimizer=optimizer_choice,
            lr0=initial_lr,
            lrf=initial_lr * final_lr_ratio,

            **augmentation_params         # 应用最小化的增强
        )

        save_dir = os.path.join(project_name, experiment_name)
        print(f"\n--- 训练完成！---")
        print(f"结果已保存在: {save_dir}")
        print(f"请关注 'weights' 子目录下的 'best.pt' 文件。")
        print("------------------\n")

    except Exception as e:
        print(f"\n!! 错误：训练过程中发生异常 !!")
        # ... (错误处理) ...
        sys.exit(1)

# --- 脚本结束 ---
print("脚本执行完毕。")