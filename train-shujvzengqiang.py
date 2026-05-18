import os
import cv2
import uuid # 用于生成唯一文件名
from flask import Flask, request, render_template_string, send_from_directory
from ultralytics import YOLO # 或者 YOLOv10
# from ultralytics import YOLOv10 as YOLO
from werkzeug.utils import secure_filename

# --- 配置 ---
UPLOAD_FOLDER = 'uploads' # 用于存放上传的图片
OUTPUT_FOLDER = 'outputs' # 用于存放带有标注的图片
MODEL_PATH = r'G:\AI\yolov10-main\Tobacco_BalancedData_StableLR\yolov10m_bal_lr001_bs16_run1\weights\best.pt'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# --- 初始化 Flask 应用和 YOLO 模型 ---
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 #限制上传大小为16MB

# 创建上传和输出目录
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("正在加载 YOLO 模型，请稍候...")
try:
    model = YOLO(MODEL_PATH)
    # 获取类别名称（如果需要显示的话）
    class_names = model.names
    print(f"模型加载成功！类别: {class_names}")
except Exception as e:
    print(f"!!! 加载模型失败: {e}")
    model = None # 设置为 None，以便后续处理

print("-" * 30)

# --- 辅助函数 ---
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# --- 网页模板 (HTML) ---
# 使用 render_template_string 直接将 HTML 嵌入代码，保持简洁
HTML_TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>YOLOv10 模型验证</title>
    <style>
        body { font-family: sans-serif; margin: 20px; background-color: #f4f4f4; }
        .container { background-color: #fff; padding: 30px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        h1 { text-align: center; color: #333; }
        form { margin-bottom: 20px; text-align: center; }
        input[type=file] { margin-bottom: 10px; }
        input[type=submit] { background-color: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer; }
        input[type=submit]:hover { background-color: #0056b3; }
        .results { display: flex; justify-content: space-around; flex-wrap: wrap; margin-top: 30px;}
        .image-box { text-align: center; margin: 15px; padding: 10px; border: 1px solid #ddd; border-radius: 5px; background-color: #fafafa; }
        .image-box img { max-width: 100%; height: auto; display: block; margin-top: 10px; border: 1px solid #ccc;}
        .error { color: red; text-align: center; margin-top: 10px;}
    </style>
</head>
<body>
    <div class="container">
        <h1>上传图片进行 YOLOv10 验证</h1>
        {% if error %}
            <p class="error">{{ error }}</p>
        {% endif %}
        <form method=post enctype=multipart/form-data>
            <input type=file name=file>
            <input type=submit value=上传并预测>
        </form>

        {% if original_filename and output_filename %}
        <div class="results">
            <div class="image-box">
                <h3>原始图片</h3>
                <img src="{{ url_for('uploaded_file', filename=original_filename) }}" alt="原始图片">
            </div>
            <div class="image-box">
                <h3>预测结果</h3>
                <img src="{{ url_for('output_file', filename=output_filename) }}" alt="预测结果">
                <!-- 可以选择性地显示类别 -->
                <!-- <p>检测到的类别: ... </p> -->
            </div>
        </div>
        {% endif %}
    </div>
</body>
</html>
"""

# --- Flask 路由 ---
@app.route('/', methods=['GET', 'POST'])
def upload_and_predict():
    if model is None:
         return render_template_string(HTML_TEMPLATE, error="错误：YOLO 模型未能加载，请检查模型路径或依赖。")

    if request.method == 'POST':
        # 检查是否有文件被上传
        if 'file' not in request.files:
            return render_template_string(HTML_TEMPLATE, error='没有选择文件')
        file = request.files['file']
        # 如果用户没有选择文件，浏览器也会提交一个空的文件名
        if file.filename == '':
            return render_template_string(HTML_TEMPLATE, error='没有选择文件')

        if file and allowed_file(file.filename):
            # 保存原始图片
            original_filename = secure_filename(file.filename)
            # 为了避免重名，加上唯一前缀
            unique_prefix = str(uuid.uuid4())[:8]
            original_saved_filename = f"{unique_prefix}_{original_filename}"
            original_filepath = os.path.join(app.config['UPLOAD_FOLDER'], original_saved_filename)
            file.save(original_filepath)

            # 使用 YOLO 模型进行预测
            try:
                results = model.predict(source=original_filepath, save=False) # 设置 save=False 避免库自动保存
                # 获取带标注的图片 (numpy array)
                # results[0].plot() 返回带有标注的 BGR numpy 数组
                annotated_image = results[0].plot()

                # 保存带标注的图片
                output_filename = f"pred_{original_saved_filename}"
                output_filepath = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
                cv2.imwrite(output_filepath, annotated_image)

                # 渲染结果页面
                return render_template_string(HTML_TEMPLATE,
                                              original_filename=original_saved_filename,
                                              output_filename=output_filename)
            except Exception as e:
                print(f"预测时发生错误: {e}")
                traceback.print_exc()
                return render_template_string(HTML_TEMPLATE, error=f"预测时发生错误: {e}")

        else:
            return render_template_string(HTML_TEMPLATE, error='不允许的文件类型')

    # GET 请求时，只显示上传表单
    return render_template_string(HTML_TEMPLATE)

# --- 用于提供上传和输出图片的路由 ---
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    # 出于安全考虑，通常生产环境不应直接暴露上传目录
    # 但对于本地测试，这是最简单的方式
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/outputs/<filename>')
def output_file(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename)

# --- 启动 Flask 应用 ---
if __name__ == '__main__':
    print("启动 Flask 应用...")
    print(f"模型路径: {MODEL_PATH}")
    print(f"请在浏览器中打开: http://127.0.0.1:5000")
    # host='0.0.0.0' 允许局域网内其他设备访问，如果只需要本机访问，用 '127.0.0.1' 或省略
    # debug=True 会在代码修改时自动重启，但不要在生产环境中使用
    app.run(host='127.0.0.1', port=5000, debug=False)