import os
import sys
import traceback
from ultralytics import YOLO
from multiprocessing import freeze_support

# --- 主程序入口保护 ---
if __name__ == '__main__':
    freeze_support()

    # --- 1. 配置核心路径 ---
    pretrained_weights = r'G:\AI\yolov10-main\yolov10m.pt' # 使用基础预训练权重
    # --- 数据配置文件，必须指向新的平衡数据集！ ---
    data_yaml_path = r'G:\AI\yolov10-main\ultralytics\cfg\datasets\data.yaml'

    print("--- 开始训练脚本 (平衡数据, 代码增强, 优化学习率, 无类别权重) ---") #<-- 更新描述
    print("步骤 1: 检查配置文件路径...")

    # 检查文件是否存在
    if not os.path.exists(pretrained_weights):
        print(f"!! 错误：预训练权重文件未找到 !! 路径: {pretrained_weights}")
        sys.exit(1)
    if not os.path.exists(data_yaml_path):
        print(f"!! 错误：数据配置文件未找到 !! 路径: {data_yaml_path}")
        sys.exit(1)

    print(f"  [✓] 预训练权重: {pretrained_weights}")
    print(f"  [✓] 数据配置文件: {data_yaml_path}")
    print("!! 重要：请务必确保 data.yaml 文件中的 train/val/test 路径已更新，指向新的平衡数据集 !!")
    print(f"!! 即指向 'G:\\data-LunWen\\ALL_data\\dataset-640x640-letterboxed2' 下的对应目录 !!\n")


    # --- 2. 定义训练参数 ---
    print("步骤 2: 设置核心训练参数...")
    epochs = 150           # 训练轮数
    batch_size = 16        # 批次大小
    img_size = 640         # 输入图像尺寸
    device = 0             # 使用的 GPU 设备 ID
    project_name = 'Tobacco_BalancedData_StableLR' # <--- 新项目名
    experiment_name = 'yolov10m_bal_lr001_bs16_run1' # <--- 新实验名 (反映低学习率)
    workers = 8            # 数据加载进程数
    patience = 50          # 早停耐心值

    print(f"  - 训练轮数: {epochs}")
    print(f"  - 批次大小: {batch_size}")
    print(f"  - 图像尺寸: {img_size}")
    print(f"  - 设备: {device}")
    print(f"  - 早停耐心值: {patience}")
    print(f"  - 结果将保存在: {os.path.join(project_name, experiment_name)}\n")


    # --- 3. 在代码中定义数据增强参数 ---
    print("步骤 3: 定义数据增强参数 (温和颜色变换, 禁用Mosaic/CopyPaste)...")
    augmentation_params = {
        'hsv_h': 0.015, 'hsv_s': 0.2, 'hsv_v': 0.2,
        'degrees': 20.0, 'translate': 0.1, 'scale': 0.3,
        'shear': 0.0, 'perspective': 0.0,
        'flipud': 0.0, 'fliplr': 0.5,
        'bgr': 0.0,
        'mosaic': 0.0, 'mixup': 0.0, 'copy_paste': 0.0
    }
    print("  使用的数据增强配置:")
    for key, value in augmentation_params.items():
        print(f"    - {key}: {value}")
    print("")

    # --- 新增：定义优化器和学习率 ---
    print("步骤 3.5: 定义优化器和学习率...")
    optimizer_choice = 'AdamW' # 或者 'SGD'
    initial_lr = 0.001        # <--- 关键：降低初始学习率！
    final_lr_ratio = 0.01     # lrf = lr0 * final_lr_ratio (保持默认)
    # 如果使用 SGD，可能需要设置 momentum (默认 0.937)
    # sgd_momentum = 0.937
    print(f"  - Optimizer: {optimizer_choice}")
    print(f"  - Initial Learning Rate (lr0): {initial_lr}")
    print(f"  - Final Learning Rate Ratio (lrf): {final_lr_ratio}\n")

    # --- 4. 初始化模型 ---
    print("步骤 4: 初始化 YOLOv10-M 模型...")
    try:
        model = YOLO(pretrained_weights)
        print("  [✓] 模型初始化成功。\n")
    except Exception as e:
        print(f"!! 错误：初始化模型时发生异常 !!")
        print(f"错误类型: {type(e).__name__}")
        print(f"错误信息: {e}")
        traceback.print_exc()
        sys.exit(1)

    # --- 5. 开始训练 ---
    print("步骤 5: 开始训练 (使用降低的学习率和代码内定义的增强)...") #<-- 更新描述
    print("(训练过程可能需要较长时间，请耐心等待...)\n")
    try:
        results = model.train(
            # 核心参数
            data=data_yaml_path,            # 指向已更新路径的 data.yaml
            epochs=epochs,
            batch=batch_size,
            imgsz=img_size,
            device=device,
            project=project_name,
            name=experiment_name,
            workers=workers,
            exist_ok=False,
            pretrained=pretrained_weights,  # 加载预训练权重
            patience=patience,            # 设置早停

            # --- 明确传递优化器和学习率 ---
            optimizer=optimizer_choice,
            lr0=initial_lr,
            lrf=initial_lr * final_lr_ratio, # 或者直接设置 lrf=0.00001
            # momentum=sgd_momentum, # 如果选择 SGD，取消注释此行

            # --- 直接传递数据增强参数 ---
            # **augmentation_params # 仍然可以这样传递，只要 key 不与上面的冲突
            # 或者为了更清晰，逐个传递 (如果担心冲突)
            hsv_h=augmentation_params['hsv_h'],
            hsv_s=augmentation_params['hsv_s'],
            hsv_v=augmentation_params['hsv_v'],
            degrees=augmentation_params['degrees'],
            translate=augmentation_params['translate'],
            scale=augmentation_params['scale'],
            shear=augmentation_params['shear'],
            perspective=augmentation_params['perspective'],
            flipud=augmentation_params['flipud'],
            fliplr=augmentation_params['fliplr'],
            mosaic=augmentation_params['mosaic'],
            mixup=augmentation_params['mixup'],
            copy_paste=augmentation_params['copy_paste'],
            # bgr 参数通常不需要设置

            # --- 不使用类别权重或外部 hyp 文件 ---
        )

        save_dir = os.path.join(project_name, experiment_name)
        print(f"\n--- 训练完成！---")
        print(f"结果已保存在: {save_dir}")
        print(f"请重点关注 'weights' 子目录下的 'best.pt' 文件 (根据早停保存)。")
        print("------------------\n")

    except Exception as e:
        print(f"\n!! 错误：训练过程中发生异常 !!")
        print(f"错误类型: {type(e).__name__}")
        print(f"错误信息: {e}")

        if "CUDA out of memory" in str(e):
            print("\n!! 检测到 CUDA 显存不足错误 !!")
            print(f"当前 batch_size={batch_size} 可能过高。")
            print("请尝试降低 batch_size (例如 12, 10 或 8) 后重新运行。")
        elif isinstance(e, SyntaxError) and "not a valid YOLO argument" in str(e):
             # 这个错误理论上不应再出现，因为我们手动设置了已知参数
             invalid_key = "未知参数"
             try: invalid_key = str(e).split("'")[1]
             except IndexError: pass
             print("\n!! 检测到参数错误 !!")
             print(f"传递的参数 '{invalid_key}' 不被支持。请仔细检查脚本中的参数名。")
        else:
            print("详细错误追踪:")
            traceback.print_exc()

        print("\n请检查错误信息...")
        print("--------------------------------------\n")
        sys.exit(1) # 训练出错退出

# --- 脚本结束 ---
print("脚本执行完毕。")