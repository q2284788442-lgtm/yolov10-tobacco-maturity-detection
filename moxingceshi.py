import cv2
import torch
from ultralytics import YOLOv10
import time

class CameraValidator:
    def __init__(self, model_path, camera_id=0, conf_thresh=0.5):
        """
        初始化摄像头验证器
        :param model_path: 模型路径（如：best.pt）
        :param camera_id: 摄像头ID（0为默认摄像头）
        :param conf_thresh: 置信度阈值
        """
        # 设备检测
        self.device = 0 if torch.cuda.is_available() else 'cpu'
        print(f"使用设备: {'GPU' if self.device == 0 else 'CPU'}")
        
        # 加载模型
        self.model = YOLOv10(model_path)
        self.model.to(self.device)
        print("✅ 模型加载成功")
        print(f"检测类别: {self.model.names}")
        
        # 摄像头设置
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise RuntimeError("无法打开摄像头")
        
        # 参数配置
        self.conf_thresh = conf_thresh
        self.fps_queue = []
        self.window_name = "YOLOv10 摄像头验证"
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        
    def process_frame(self, frame):
        """处理单帧并返回检测结果"""
        # 执行推理
        results = self.model.predict(
            source=frame,
            conf=self.conf_thresh,
            imgsz=640,  # 与训练尺寸一致
            device=self.device,
            verbose=False
        )
        
        # 绘制结果
        annotated_frame = results[0].plot()
        
        # 添加FPS显示
        if hasattr(self, 'last_time'):
            fps = 1 / (time.time() - self.last_time)
            self.fps_queue.append(fps)
            avg_fps = sum(self.fps_queue[-10:]) / len(self.fps_queue[-10:])
            cv2.putText(annotated_frame, f"FPS: {avg_fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        self.last_time = time.time()
        return annotated_frame
    
    def run(self):
        """主运行循环"""
        print("\n摄像头验证说明：")
        print("1. 按 'ESC' 键退出")
        print("2. 按 'S' 键保存当前帧")
        print("3. 按 '+'/'-' 调整置信度阈值")
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("⚠️ 无法获取摄像头帧")
                    break
                
                # 处理帧
                result_frame = self.process_frame(frame)
                
                # 显示结果
                cv2.imshow(self.window_name, result_frame)
                
                # 键盘控制
                key = cv2.waitKey(1)
                if key == 27:  # ESC退出
                    break
                elif key == ord('s'):  # 保存截图
                    cv2.imwrite(f"capture_{int(time.time())}.jpg", result_frame)
                    print("截图已保存")
                elif key == ord('+'):
                    self.conf_thresh = min(0.9, self.conf_thresh + 0.05)
                    print(f"置信度阈值增至: {self.conf_thresh:.2f}")
                elif key == ord('-'):
                    self.conf_thresh = max(0.1, self.conf_thresh - 0.05)
                    print(f"置信度阈值降至: {self.conf_thresh:.2f}")
                    
        finally:
            self.cap.release()
            cv2.destroyAllWindows()
            print("摄像头验证结束")

if __name__ == "__main__":
    # 配置参数
    model_path = r"G:\AI\yolov10-main\Tobacco_BalancedData_StableLR\yolov10m_bal_lr001_bs16_run1\weights\best.pt"
    
    # 运行验证
    validator = CameraValidator(model_path, camera_id=0, conf_thresh=0.5)
    validator.run()