import os
import sys
import traceback
from ultralytics import YOLOv10 # 或者根据你之前的经验，如果需要用 YOLOv10
# from ultralytics import YOLOv10 as YOLO
from multiprocessing import freeze_support

# --- 主程序入口保护 ---
if __name__ == '__main__':
    freeze_support()

    # --- 1. 配置路径 ---
    weights_path = r'G:\AI\yolov10-main\Tobacco_FinalFinetune\yolov10m_finalBal_lr00007\weights\best.pt'
    # --- 数据配置文件，应指向包含平衡数据集test路径的yaml ---
    # 假设 data.yaml 已经被修改或确认指向了 G:\data-LunWen\ALL_data\dataset-640x640-letterboxed2
    data_yaml_path = r'G:\AI\yolov10-main\ultralytics\cfg\datasets\data.yaml'
    # --- 或者，你可以创建一个专门指向平衡测试集的yaml，例如 data_balanced.yaml ---
    # data_balanced_yaml_path = r'G:\AI\yolov10-main\ultralytics\cfg\datasets\data_balanced.yaml'

    print("--- 开始模型验证脚本 (在平衡测试集上评估) ---")
    print("步骤 1: 检查文件路径...")

    # 检查权重文件
    if not os.path.exists(weights_path):
        print(f"!! 错误：权重文件未找到 !! 路径: {weights_path}")
        sys.exit(1)
    # 检查数据配置文件
    if not os.path.exists(data_yaml_path):
        print(f"!! 错误：数据配置文件未找到 !! 路径: {data_yaml_path}")
        print("!! 请确保此 yaml 文件存在，并且其 'test' 键指向 'G:\\data-LunWen\\ALL_data\\dataset-640x640-letterboxed2\\test\\images' !!")
        sys.exit(1)

    print(f"  [✓] 待验证权重: {weights_path}")
    print(f"  [✓] 数据配置文件: {data_yaml_path}")
    print("!! 将使用此数据文件中的 'test' 路径 (应指向平衡后的测试集) 进行验证 !!")
    print("-" * 30 + "\n")

    # --- 2. 设置验证参数 ---
    img_size = 640
    batch_size = 16 # 可根据显存调整
    device = 0
    project_name = 'Tobacco_Validation_BalancedTest' # 新项目名
    experiment_name = 'yolov10m_best_bal_on_bal_test' # 新实验名
    save_json = True
    save_hybrid = True # 保存YOLO格式+置信度的标签
    conf_threshold = 0.001 # 验证时通常设得很低
    iou_threshold = 0.6 # NMS IoU阈值

    print("步骤 2: 设置验证参数...")
    print(f"  - 图像尺寸: {img_size}")
    print(f"  - 批次大小: {batch_size}")
    print(f"  - 置信度阈值 (conf): {conf_threshold}")
    print(f"  - NMS IoU 阈值 (iou): {iou_threshold}")
    print(f"  - 结果将保存在: {os.path.join(project_name, experiment_name)}")
    print("-" * 30 + "\n")

    # --- 3. 初始化模型 ---
    print("步骤 3: 初始化 YOLO 模型...")
    try:
        model = YOLOv10(weights_path)
        # 确认模型加载的类别名称是否正确
        print(f"  模型加载的类别: {model.names}")
        if len(model.names) != 4 or list(model.names.values()) != ['ChengShu', 'JiaShu', 'QianShu', 'ShangShu']:
             print("!! 警告: 模型加载的类别与预期不符，请检查权重文件或其来源 !!")
        else:
             print("  [✓] 模型类别名称与预期一致。")
        print("  [✓] 模型加载成功。\n")
    except Exception as e:
        print(f"!! 错误：加载模型时发生异常 !!")
        print(f"错误类型: {type(e).__name__}")
        print(f"错误信息: {e}")
        traceback.print_exc()
        sys.exit(1)

    # --- 4. 执行验证 ---
    print("步骤 4: 开始在平衡测试集上进行验证...")
    print("(使用的测试集是: G:\\data-LunWen\\ALL_data\\dataset-640x640-letterboxed2\\test)\n")
    try:
        metrics = model.val(
            data=data_yaml_path, # 使用 data.yaml 指定的数据集路径
            imgsz=img_size,
            batch=batch_size,
            device=device,
            project=project_name,
            name=experiment_name,
            exist_ok=False,
            save_json=save_json,
            save_hybrid=save_hybrid,
            conf=conf_threshold,
            iou=iou_threshold,
            split='test'            # 明确使用 'test' 分割
        )

        print("\n--- 验证完成 (平衡测试集)！---")
        print("整体性能指标:")
        # 访问 box 相关的指标
        print(f"  mAP50-95: {metrics.box.map:.4f}")
        print(f"  mAP50:    {metrics.box.map50:.4f}")
        print(f"  mAP75:    {metrics.box.map75:.4f}")

        print("\n各类别性能指标 (mAP50-95):")
        if hasattr(metrics.box, 'maps') and model.names: # 检查是否存在 maps 和 names
             class_maps = metrics.box.maps # 通常是 numpy 数组
             for i, class_name in model.names.items(): # model.names 是 {id: name} 字典
                  if i < len(class_maps): # 确保索引有效
                       print(f"  - {class_name}: {class_maps[i]:.4f}")
                  else:
                       print(f"  - {class_name}: (数据不可用)")
        else:
            print("  无法获取各类别详细性能指标。")


        save_dir = metrics.save_dir # 从 metrics 对象获取保存目录
        print(f"\n详细结果、图表和预测已保存在: {save_dir}")
        print("------------------\n")

    except Exception as e:
        print(f"\n!! 错误：验证过程中发生异常 !!")
        print(f"错误类型: {type(e).__name__}")
        print(f"错误信息: {e}")

        if "Dataset not found" in str(e) or "No labels found" in str(e) or "Can not find data file" in str(e):
             print("\n!! 检测到数据集错误 !!")
             print(f"请确认 '{data_yaml_path}' 文件存在，并且其 'test' 键指向了正确的 **平衡后测试集** 图片目录:")
             print(r"  'G:\data-LunWen\ALL_data\dataset-640x640-letterboxed2\test\images'")
             print(f"同时确认该目录下相应的 'labels' 文件夹和标签文件存在。")
        elif "CUDA out of memory" in str(e):
            print("\n!! 检测到 CUDA 显存不足错误 !!")
            print(f"当前验证 batch_size={batch_size} 可能过高。")
            print("请尝试降低 batch_size (例如 8 或更低) 后重新运行。")
        elif isinstance(e, AttributeError) and "'dict' object has no attribute 'shape'" in str(e):
             print("\n!! 检测到 NMS 错误 !!")
             print("模型输出格式与后处理不兼容。尝试在脚本开头使用 'from ultralytics import YOLOv10 as YOLO'。")
             print("如果已经是 YOLOv10，尝试更新 ultralytics 库: 'pip install -U ultralytics'")
        else:
            print("详细错误追踪:")
            traceback.print_exc()

        print("\n请检查错误信息...")
        print("--------------------------------------\n")
        sys.exit(1)

# --- 脚本结束 ---
print("脚本验证执行完毕。")