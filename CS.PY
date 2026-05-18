
     
import yaml # 确保已经 pip install PyYAML
import os # 导入 os 模块以使用 os.path.basename

model_config_path = r'G:\AI\yolov10-main\ultralytics\cfg\datasets\yolov10m.yaml'

try:
    # --- 在 open 函数中添加 encoding='utf-8' ---
    with open(model_config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    if config and 'loss' in config and 'cls' in config['loss'] and 'weight' in config['loss']['cls']:
        weights = config['loss']['cls']['weight']
        print(f"模型配置文件 ({os.path.basename(model_config_path)}) 中找到权重: {weights}")
        # 这里可以进一步检查权重值是否符合预期
        # 例如，检查列表长度是否为 4:
        if isinstance(weights, list) and len(weights) == 4:
             print("权重列表长度符合预期 (4个类别)。")
        else:
             print(f"警告: 权重列表格式或长度异常: {weights}")
    else:
        print(f"错误: 在模型配置文件 ({os.path.basename(model_config_path)}) 中未找到 'loss.cls.weight' 配置。")
        print("请确保文件中有以下结构:")
        print("""
        loss:
          cls:
            weight: [w1, w2, w3, w4]
        """)

except FileNotFoundError:
    print(f"错误: 文件未找到 - {model_config_path}")
except yaml.YAMLError as e:
    print(f"错误: 解析 YAML 文件时出错 - {model_config_path}")
    print(f"YAML 错误: {e}")
except Exception as e:
    print(f"错误: 读取或处理模型配置文件时发生未知错误: {e}")