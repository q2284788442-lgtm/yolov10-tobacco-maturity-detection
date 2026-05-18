from ultralytics import YOLOv10
if __name__ == '__main__':
    model=YOLOv10(r'G:\AI\yolov10-main\runs\detect\yolov10m_custom\weights\best.pt')
    img_url=r"C:\Users\Administrator\Desktop\毕业论文\素材\训练文件\dataself\JiaShu\100622126_7.06.png"
    resylts=model(img_url,save=True)