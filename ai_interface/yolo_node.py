"""Laptop-side YOLO detection node.

Runs YOLO11s continuously on RGB frames for visual overlay,
plus hotspot-triggered detection for anomaly investigation,
plus on-demand scanning for vision queries.
"""

import json
import time
import base64
import threading
import numpy as np
import cv2
import roslibpy

ROSBRIDGE_HOST = "172.20.10.2"
ROSBRIDGE_PORT = 9090
CONFIDENCE_THRESHOLD = 0.30
COOLDOWN_SEC = 5
CONTINUOUS_INTERVAL = 1.0  # ~1 FPS continuous scanning (saves CPU/RAM)


def main():
    print("[YOLO] Loading YOLO11s model...")
    from ultralytics import YOLO
    model = YOLO("yolo11s.pt")
    model(np.zeros((480, 640, 3), dtype=np.uint8), conf=CONFIDENCE_THRESHOLD, verbose=False)
    print("[YOLO] Model loaded and warmed up")

    client = roslibpy.Ros(host=ROSBRIDGE_HOST, port=ROSBRIDGE_PORT)
    client.run()
    print(f"[YOLO] Connected to rosbridge at ws://{ROSBRIDGE_HOST}:{ROSBRIDGE_PORT}")

    latest_frame = {"img": None, "stamp": 0.0}
    last_detection_time = 0.0
    lock = threading.Lock()

    # Subscribe to compressed RGB image
    def on_image(msg):
        try:
            jpg_data = base64.b64decode(msg["data"])
            arr = np.frombuffer(jpg_data, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                with lock:
                    latest_frame["img"] = img
                    latest_frame["stamp"] = time.time()
        except Exception as e:
            print(f"[YOLO] Image decode error: {e}")

    roslibpy.Topic(
        client, "/ascamera/camera_publisher/rgb0/image_compressed",
        "sensor_msgs/CompressedImage", throttle_rate=200,
    ).subscribe(on_image)

    # --- Topic publishers ---
    det_topic = roslibpy.Topic(client, "/anomaly/detection", "std_msgs/String")
    vis_topic = roslibpy.Topic(client, "/yolo/detections", "std_msgs/String")
    scan_result_topic = roslibpy.Topic(client, "/yolo/scan_result", "std_msgs/String")
    color_img_topic = roslibpy.Topic(client, "/camera/color_compressed", "sensor_msgs/CompressedImage")

    # --- Continuous detection loop (Feature 1: visual overlay) ---
    def continuous_loop():
        while client.is_connected:
            with lock:
                img = latest_frame["img"]
                age = time.time() - latest_frame["stamp"]
            if img is None or age > 2.0:
                vis_topic.publish(roslibpy.Message({
                    "data": json.dumps({"frame_w": 640, "frame_h": 480, "detections": []})
                }))
                time.sleep(CONTINUOUS_INTERVAL)
                continue

            results = model(img.copy(), conf=CONFIDENCE_THRESHOLD, verbose=False)
            h, w = img.shape[:2]
            detections = []
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                label = results[0].names[cls_id]
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                detections.append({
                    "label": label, "confidence": round(conf, 3),
                    "bbox": [round(x1), round(y1), round(x2), round(y2)],
                })

            vis_topic.publish(roslibpy.Message({
                "data": json.dumps({"frame_w": w, "frame_h": h, "detections": detections})
            }))

            # Republish color JPEG (the input was decoded to BGR color by cv2)
            _, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 40])
            color_img_topic.publish(roslibpy.Message({
                "format": "jpeg",
                "data": base64.b64encode(jpg).decode(),
            }))

            time.sleep(CONTINUOUS_INTERVAL)

    threading.Thread(target=continuous_loop, daemon=True).start()
    print("[YOLO] Continuous detection started (~1 FPS)")

    # --- Hotspot-triggered detection (for anomaly investigation) ---
    def on_hotspots(msg):
        nonlocal last_detection_time
        try:
            data = json.loads(msg["data"])
        except (json.JSONDecodeError, KeyError, TypeError):
            return
        if data.get("count", 0) == 0:
            return
        now = time.time()
        if now - last_detection_time < COOLDOWN_SEC:
            return
        with lock:
            img = latest_frame["img"]
            img_age = now - latest_frame["stamp"]
        if img is None or img_age > 2.0:
            return

        results = model(img, conf=CONFIDENCE_THRESHOLD, verbose=False)
        boxes = results[0].boxes
        if len(boxes) == 0:
            return

        last_detection_time = time.time()
        hotspots = data.get("hotspots", [])
        peak_temp = max((h.get("temp_c", 0) for h in hotspots), default=0)

        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = results[0].names[cls_id]
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            det_topic.publish(roslibpy.Message({"data": json.dumps({
                "label": label, "confidence": round(conf, 3),
                "bbox": [round(x1), round(y1), round(x2), round(y2)],
                "hotspot_temp_c": round(peak_temp, 1), "timestamp": time.time(),
            })}))

    roslibpy.Topic(client, "/thermal/hotspots", "std_msgs/String",
                   throttle_rate=1000).subscribe(on_hotspots)

    # --- On-demand scan (for "what do you see?" queries) ---
    def on_scan_request(msg):
        with lock:
            img = latest_frame["img"]
            img_age = time.time() - latest_frame["stamp"]
        if img is None or img_age > 2.0:
            scan_result_topic.publish(roslibpy.Message({
                "data": json.dumps({"scan": True, "detections": [], "error": "no_frame"})
            }))
            return
        results = model(img, conf=CONFIDENCE_THRESHOLD, verbose=False)
        detections = []
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = results[0].names[cls_id]
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            detections.append({"label": label, "confidence": round(conf, 3),
                               "bbox": [round(x1), round(y1), round(x2), round(y2)]})
        scan_result_topic.publish(roslibpy.Message({
            "data": json.dumps({"scan": True, "detections": detections})
        }))
        print(f"[YOLO] On-demand scan: {len(detections)} objects found")

    roslibpy.Topic(client, "/yolo/scan_request", "std_msgs/String").subscribe(on_scan_request)

    print("[YOLO] Ready — continuous + hotspot + on-demand detection")

    try:
        while client.is_connected:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[YOLO] Shutting down...")
    finally:
        client.terminate()


if __name__ == "__main__":
    main()
