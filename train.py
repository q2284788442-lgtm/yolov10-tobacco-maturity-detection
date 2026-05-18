import os
import sys
import traceback
from ultralytics import YOLO
from multiprocessing import freeze_support

# --- 主程序入口保护 ---
if __name__ == '__main__':
    freeze_support()

    # --- 1. 配置核心路径 ---
    # --- 指向你修改过的模型配置文件 ---
    model_config_path = r'G:\AI\yolov10-main\ultralytics\cfg\datasets\yolov10m.yaml' # <--- 使用你修改的库内文件路径
    pretrained_weights = r'G:\AI\yolov10-main\yolov10m.pt' # 预训练权重路径 (用于 train 函数加载)
    data_yaml_path = r'G:\AI\yolov10-main\ultralytics\cfg\datasets\data.yaml' # 数据配置文件
    # --- 仍然使用 hyp 文件控制增强等超参数 ---
    hyp_yaml_path = r'G:\AI\yolov10-main\ultralytics\cfg\datasets\my_hyp.yaml' # <--- 包含增强设置, 但 *不含* loss/cls_pw

    print("--- 开始训练脚本 (使用指定模型文件定义权重/损失, hyp 文件定义增强) ---")
    print("步骤 1: 检查配置文件路径...")

    # 检查文件是否存在
    if not os.path.exists(model_config_path):
        print(f"!! 错误：模型配置文件未找到 !! 路径: {model_config_path}")
        print("!! 请确认你已经修改并保存了该文件，或者路径有误 !!")
        sys.exit(1)
    if not os.path.exists(pretrained_weights):
        print(f"!! 错误：预训练权重文件未找到 !! 路径: {pretrained_weights}")
        sys.exit(1)
    if not os.path.exists(data_yaml_path):
        print(f"!! 错误：数据配置文件未找到 !! 路径: {data_yaml_path}")
        sys.exit(1)
    if not os.path.exists(hyp_yaml_path): # 检查 hyp 文件是否存在
        print(f"!! 错误：超参数文件未找到 !! 路径: {hyp_yaml_path}")
        sys.exit(1)

    print(f"  [✓] 模型配置文件: {model_config_path}")
    print(f"  [✓] 预训练权重: {pretrained_weights}")
    print(f"  [✓] 数据配置文件: {data_yaml_path}")
    print(f"  [✓] 超参数文件: {hyp_yaml_path}")
    print(f"请确保 {os.path.basename(model_config_path)} 文件包含正确的 'loss:' 配置块。")
    print(f"请确保 {os.path.basename(hyp_yaml_path)} 文件不包含 'cls_pw' 或 'loss:' 相关配置。\n")

    # --- 2. 定义训练参数 ---
    print("步骤 2: 设置核心训练参数...")
    epochs = 150
    batch_size = 16 # 保持 16
    img_size = 640
    device = 0
    project_name = 'Tobacco_Maturity_ModelLossW_NoMosaic' # 项目名
    experiment_name = 'yolov10m_modelCW_hypAug_bs16_run1'# 实验名
    workers = 8

    print(f"  - 训练轮数: {epochs}")
    print(f"  - 批次大小: {batch_size}")
    print(f"  - 图像尺寸: {img_size}")
    print(f"  - 设备: {device}")
    print(f"  - 结果将保存在: {os.path.join(project_name, experiment_name)}")
    print(f"  - 增强等超参数将从: {hyp_yaml_path} 加载\n")

    # --- (步骤 3/4 由模型和 hyp 文件处理) ---
    print("步骤 3/4: 类别权重/损失在模型配置文件中定义, 增强参数在超参数文件中定义。\n")

    # --- 5. 初始化模型 ---
    print(f"步骤 5: 初始化 YOLOv10 模型 (从 {model_config_path})...")
    try:
        # --- 使用指定的模型 YAML 初始化模型 ---
        model = YOLO(model_config_path) # <--- 指向包含 loss 配置的 .yaml 文件
        print(f"  [✓] 模型结构和损失配置从 {model_config_path} 初始化成功。\n")
    except Exception as e:
        print(f"!! 错误：初始化模型时发生异常 !!")
        print(f"请检查 {model_config_path} 文件语法是否正确。")
        print(f"错误类型: {type(e).__name__}")
        print(f"错误信息: {e}")
        traceback.print_exc()
        sys.exit(1)

    # --- 6. 开始训练 ---
    print(f"步骤 6: 开始训练 (使用 {os.path.basename(hyp_yaml_path)} 加载超参数)...")
    print(f"(将加载预训练权重: {pretrained_weights})")
    print("(训练过程可能需要较长时间，请耐心等待...)\n")
    try:
        results = model.train(
            data=data_yaml_path,
            epochs=epochs,
            batch=batch_size,
            imgsz=img_size,
            device=device,
            project=project_name,
            name=experiment_name,
            workers=workers,
            exist_ok=False,
            # --- 在 train 函数中加载预训练权重 ---
            pretrained=pretrained_weights, # <--- 加载 .pt 权重
            # --- 仍然使用 cfg 加载 hyp 文件以控制增强等 ---
            cfg=hyp_yaml_path,
        )

        save_dir = os.path.join(project_name, experiment_name)
        print(f"\n--- 训练完成！---")
        print(f"结果已保存在: {save_dir}")
        print(f"请重点关注 'weights' 子目录下的 'best.pt' 文件。")
        print("------------------\n")

    except Exception as e:
        print(f"\n!! 错误：训练过程中发生异常 !!")
        # ... (错误处理保持不变)
        if "CUDA out of memory" in str(e):
            print("\n!! 检测到 CUDA 显存不足错误 !!")
            print(f"当前 batch_size={batch_size} 可能过高。")
            print("请尝试降低 batch_size (例如 12, 10 或 8) 后重新运行。")
        else:
            print("详细错误追踪:")
            traceback.print_exc()
        sys.exit(1)

# --- 脚本结束 ---
print("脚本执行完毕。")