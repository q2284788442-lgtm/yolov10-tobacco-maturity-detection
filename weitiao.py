import os
import sys
import traceback
from ultralytics import YOLOv10 # 或 YOLOv10
from multiprocessing import freeze_support

# --- 主程序入口保护 ---
if __name__ == '__main__':
    freeze_support()

    # --- 1. 配置核心路径 ---
    # --- 加载上一轮（基于第一次平衡数据）的最佳权重 ---
    pretrained_weights = r'G:\AI\yolov10-main\Tobacco_BalancedData_StableLR\yolov10m_bal_lr001_bs16_run1\weights\best.pt'
    # --- 数据配置文件，必须指向最终平衡的数据集！ ---
    data_yaml_path = r'G:\AI\yolov10-main\ultralytics\cfg\datasets\data_final_balanced.yaml' # <--- 指向包含最终数据集路径的 YAML

    print("--- 开始最终微调脚本 (加载best.pt, 在最终平衡增强数据集上微调) ---")
    print("步骤 1: 检查配置文件路径...")

    # 检查文件是否存在
    if not os.path.exists(pretrained_weights):
        print(f"!! 错误：要加载的权重文件未找到 !! 路径: {pretrained_weights}")
        sys.exit(1)
    if not os.path.exists(data_yaml_path):
        print(f"!! 错误：指向最终数据集的数据配置文件未找到 !! 路径: {data_yaml_path}")
        sys.exit(1)

    print(f"  [✓] 加载权重进行微调: {pretrained_weights}")
    print(f"  [✓] 数据配置文件 (最终平衡数据集): {data_yaml_path}")
    print("!! 确保 data.yaml 指向第二次处理后的最终训练/验证集 !!\n")


    # --- 2. 定义微调参数 ---
    print("步骤 2: 设置微调参数...")
    epochs = 100           # 微调轮数 (可以适当增加到 30-50 观察效果)
    batch_size = 16        # 批次大小
    img_size = 640         # 图像尺寸
    device = 0             # GPU 设备 ID
    project_name = 'Tobacco_FinalFinetune' # <--- 新项目名
    experiment_name = 'yolov10m_finalBal_lr00007' # <--- 新实验名
    workers = 8            # 数据加载进程数
    patience = 15          # 微调耐心值可以设置得更敏感一些

    print(f"  - 微调轮数: {epochs}")
    print(f"  - 批次大小: {batch_size}")
    print(f"  - 图像尺寸: {img_size}")
    print(f"  - 设备: {device}")
    print(f"  - 早停耐心值: {patience}")
    print(f"  - 结果将保存在: {os.path.join(project_name, experiment_name)}\n")


    # --- 3. 定义训练时数据增强参数 (保持与之前成功训练时一致即可) ---
    #    因为离线增强已经完成了困难样本的多样化，训练时只需常规增强
    print("步骤 3: 定义训练时数据增强参数 (常规设置)...")
    augmentation_params = {
        'hsv_h': 0.015, 'hsv_s': 0.2, 'hsv_v': 0.2,
        'degrees': 20.0, 'translate': 0.1, 'scale': 0.3, # 或许可以稍微减弱? scale: 0.2?
        'shear': 0.0, 'perspective': 0.0,
        'flipud': 0.0, 'fliplr': 0.5,
        'bgr': 0.0,
        'mosaic': 0.0, 'mixup': 0.0, 'copy_paste': 0.0
    }
    print("  使用的数据增强配置:")
    for key, value in augmentation_params.items():
        print(f"    - {key}: {value}")
    print("")

    # --- 定义优化器和极低的学习率 ---
    print("步骤 3.5: 定义优化器和微调学习率...")
    optimizer_choice = 'AdamW'
    initial_lr = 0.00007       # 使用之前确定的微调学习率
    final_lr_ratio = 0.01
    print(f"  - Optimizer: {optimizer_choice}")
    print(f"  - Initial Learning Rate (lr0): {initial_lr}")
    print(f"  - Final Learning Rate Ratio (lrf): {final_lr_ratio}\n")

    # --- 4. 初始化模型 ---
    print("步骤 4: 初始化 YOLOv10-M 模型...")
    try:
        model = YOLOv10(pretrained_weights)
        print(f"  [✓] 模型从 {pretrained_weights} 加载成功。\n")
    except Exception as e:
        # ... (错误处理) ...
        sys.exit(1)

    # --- 5. 开始微调训练 ---
    print("步骤 5: 开始在最终平衡数据集上微调训练...")
    print("(训练时间应该不长...)\n")
    try:
        results = model.train(
            data=data_yaml_path,            # 指向最终平衡数据集的 data.yaml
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
            patience=patience,

            optimizer=optimizer_choice,
            lr0=initial_lr,
            lrf=initial_lr * final_lr_ratio,

            **augmentation_params
        )

        save_dir = os.path.join(project_name, experiment_name)
        print(f"\n--- 最终微调训练完成！---")
        print(f"结果已保存在: {save_dir}")
        print(f"请关注 'weights' 子目录下的 'best.pt' 文件。")
        print("------------------\n")

    except Exception as e:
        # ... (错误处理保持不变) ...
        sys.exit(1)

# --- 脚本结束 ---
print("脚本执行完毕。")