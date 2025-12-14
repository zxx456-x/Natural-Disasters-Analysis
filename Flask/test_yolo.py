from ultralytics import YOLO

model = YOLO("yolov8n.pt") 
results = model("test.jpg") 

print(len(results[0].boxes))