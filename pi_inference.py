
#!/usr/bin/env python3
"""
Hand Sign Object Detection — Elder Care Mobility Assistant
Raspberry Pi 4 Model B  |  YOLOv8n Detection  |  NCNN format

Install:
    pip install ultralytics opencv-python

Usage:
    python pi_inference.py --model ./best_ncnn_model --camera 0
    python pi_inference.py --model ./best.pt         --camera 0
"""

import cv2, time, argparse
from ultralytics import YOLO

SIGN_TO_LOCATION = {
    0: "Home position / Bed",
    1: "Bathroom",
    2: "Kitchen",
    3: "Front door",
    4: "Living room",
    5: "Second floor ladder",
}
CLASS_NAMES    = ["0","1","2","3","4","5","null"]
CONF_THRESHOLD = 0.45
CONFIRM_FRAMES = 20   # hold sign ~1.5s before triggering
IMGSZ          = 320


def publish_detection(sign_idx, confidence):
    location  = SIGN_TO_LOCATION.get(sign_idx, "unknown")
    timestamp = time.strftime("%H:%M:%S")
    print(f"[{timestamp}] NAVIGATE | sign={sign_idx}  "
          f"dest={location:<25}  conf={confidence:.1%}")
    # TODO: replace with your robot controller command


def main(model_path, camera_id):
    model = YOLO(model_path, task="detect")
    cap   = cv2.VideoCapture(camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    hold_counter = 0
    last_sign    = None
    triggered    = False
    fps_times    = []

    print("=" * 50)
    print("  Elder Care Hand Sign Detection")
    print("=" * 50)
    print("  Press Q to quit")

    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret: break

        results   = model.predict(frame, imgsz=IMGSZ,
                                   conf=CONF_THRESHOLD, verbose=False)[0]
        annotated = results.plot()

        # Best detection (ignore null class for navigation)
        current_sign = None
        current_conf = 0.0
        if results.boxes and len(results.boxes):
            for i in range(len(results.boxes)):
                cls_id = int(results.boxes.cls[i])
                conf   = float(results.boxes.conf[i])
                # Skip null class (last class index)
                if cls_id < len(CLASS_NAMES)-1 and conf > current_conf:
                    current_sign = cls_id
                    current_conf = conf

        # Debounce
        if current_sign is not None:
            if current_sign == last_sign:
                hold_counter = min(hold_counter+1, CONFIRM_FRAMES)
            else:
                hold_counter = 0
                triggered    = False
                last_sign    = current_sign
        else:
            hold_counter = max(0, hold_counter-1)
            if hold_counter == 0:
                last_sign = None
                triggered = False

        if hold_counter >= CONFIRM_FRAMES and not triggered:
            publish_detection(current_sign, current_conf)
            triggered = True

        # HUD
        color = (0,220,0) if current_sign is not None else (100,100,100)
        if current_sign is not None:
            loc = SIGN_TO_LOCATION.get(current_sign, "?")
            cv2.putText(annotated, f"Sign {current_sign} -> {loc}",
                        (10,38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(annotated, f"Conf: {current_conf:.0%}",
                        (10,70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            bar = int((hold_counter/CONFIRM_FRAMES)*220)
            cv2.rectangle(annotated,(10,82),(230,100),(50,50,50),-1)
            cv2.rectangle(annotated,(10,82),(10+bar,100),color,-1)
        else:
            cv2.putText(annotated, "Waiting for sign...",
                        (10,38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150,150,150), 2)
        if triggered:
            cv2.putText(annotated, "NAVIGATING!",
                        (10,125), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

        # FPS
        fps_times.append(time.time()-t0)
        if len(fps_times)>30: fps_times.pop(0)
        fps = 1/(sum(fps_times)/len(fps_times))
        cv2.putText(annotated, f"FPS:{fps:.0f}",
                    (annotated.shape[1]-80,28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1)

        cv2.imshow("Hand Sign Detection", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"): break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",  default="./best.pt")
    ap.add_argument("--camera", default=0, type=int)
    args = ap.parse_args()
    main(args.model, args.camera)
