from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
from keras.models import load_model
from werkzeug.utils import secure_filename
import os
from ultralytics import YOLO
from flask import send_file

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="runs"
)

# Loading the model
model = load_model('disaster.h5')
yolo_model = YOLO("yolov8n.pt")
print("Loaded model from disk")


@app.route('/result_image/<path:filename>')
def get_result_image(filename):
    return send_file(filename, mimetype='image/jpeg')

@app.route('/', methods=['GET'])
def index():
    return render_template('home.html')

@app.route('/home', methods=['GET'])
def home():
    return render_template('home.html')

@app.route('/intro', methods=['GET'])
def about():
    return render_template('intro.html')

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    return render_template('upload.html')

def yolo_detect(image_path):
    results = yolo_model(image_path, save=True, conf=0.25)

    r = results[0]
    boxes = r.boxes

    detections = []

    if boxes is not None:
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()

            detections.append({
                "class": yolo_model.names[cls_id],
                "confidence": round(conf, 3),
                "bbox": [round(x, 1) for x in xyxy]
            })

    save_dir = r.save_dir
    filename = os.path.basename(image_path)
    result_image_path = os.path.join(save_dir, filename)

    return len(detections), detections, result_image_path

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'})

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Invalid image'})

    # 1. 保存上传图片
    temp_filename = secure_filename(file.filename)
    file.save(temp_filename)

    # 2. YOLO 检测 + 画框
    count, detections, result_img_path = yolo_detect(temp_filename)
    # os.remove(temp_filename)
    return jsonify({
    "count": count,
    "detections": detections,
    "image_url": "/result_image/" + result_img_path.replace("\\", "/")
})




if __name__ == '__main__':
    app.run(debug=False, threaded=True)