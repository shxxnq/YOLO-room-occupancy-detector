import cv2
from ultralytics import YOLO
from flask import Flask, render_template, jsonify
import threading

app = Flask(__name__)
model = YOLO("yolov8n.pt")

person_count = 0
lock = threading.Lock()

# 検出信頼度のしきい値（誤検出が多い/検出されない場合はここを調整）
CONF_THRESHOLD = 0.4


def detect_loop():
    global person_count
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)

        count = sum(
            1
            for box in results[0].boxes
            if int(box.cls[0]) == 0 and float(box.conf[0]) >= CONF_THRESHOLD
        )

        with lock:
            person_count = count


thread = threading.Thread(target=detect_loop, daemon=True)
thread.start()


@app.route("/")
def index():
    return render_template("hello.html")


@app.route("/api/count")
def api_count():
    with lock:
        count = person_count

    return jsonify({
        "status": "ok",
        "count": count,
    })


if __name__ == "__main__":
    # host="0.0.0.0" にすることで、同じWi-Fi内の他端末（スマホ等）からもアクセス可能になる
    app.run(host="0.0.0.0", port=5000, debug=False)
