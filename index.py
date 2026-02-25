import cv2
import numpy as np
import math
from ultralytics import YOLO

# ===============================
# CONFIG
# yolo task=detect mode=predict model=runs/detect/train3/weights/best.pt source=WIN_20260212_18_03_00_Pro.jpg
# ===============================
CAM_INDEX = 1

MODEL_PATH = r"D:\Project\measurement-system\dataset\runs\detect\train3\weights\best.pt"

pixel_per_mm = None
calibration_points = []
calibrated = False

roi_start = None
roi_end = None
drawing = False

model = YOLO(MODEL_PATH)

def mouse_event(event,x,y,flags,param):
    global calibration_points
    global calibrated
    global pixel_per_mm
    global roi_start,roi_end,drawing

    if not calibrated:

        if event==cv2.EVENT_LBUTTONDOWN:
            calibration_points.append((x,y))
            print("klik kalibrasi:",x,y)

            if len(calibration_points)==2:
                px = math.dist(
                    calibration_points[0],
                    calibration_points[1])

                real_mm=float(
                    input("masukkan panjang asli(mm): ")
                )

                pixel_per_mm = px/real_mm
                calibrated=True
                print("kalibrasi selesai")

    else:

        if event==cv2.EVENT_LBUTTONDOWN:
            drawing=True
            roi_start=(x,y)
            roi_end=(x,y)

        elif event==cv2.EVENT_MOUSEMOVE:
            if drawing:
                roi_end=(x,y)

        elif event==cv2.EVENT_LBUTTONUP:
            drawing=False
            roi_end=(x,y)

cap=cv2.VideoCapture(
        CAM_INDEX,
        cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*'MJPG'))

cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)

cv2.namedWindow("AutoMeasure Hybrid")
cv2.setMouseCallback(
    "AutoMeasure Hybrid",
    mouse_event)

while True:

    ret,frame=cap.read()
    if not ret:
        break

    results = model(frame, conf=0.5, verbose=False)

    if calibrated:

        for r in results:
            for box in r.boxes:

                x1,y1,x2,y2 = map(int, box.xyxy[0])

                cv2.rectangle(frame,
                              (x1,y1),
                              (x2,y2),
                              (255,0,0),
                              2)

                w_px = x2-x1
                h_px = y2-y1

                w_mm = w_px/pixel_per_mm
                h_mm = h_px/pixel_per_mm

                cv2.putText(frame,
                            f"YOLO {w_mm:.2f}x{h_mm:.2f}mm",
                            (x1,y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (255,0,0),
                            2)

    if roi_start and roi_end:

        cv2.rectangle(frame,
                      roi_start,
                      roi_end,
                      (0,255,0),
                      2)

        if calibrated:

            w_px=abs(
                roi_end[0]-roi_start[0])

            h_px=abs(
                roi_end[1]-roi_start[1])

            w_mm=w_px/pixel_per_mm
            h_mm=h_px/pixel_per_mm

            cv2.putText(frame,
                        f"MANUAL {w_mm:.2f}x{h_mm:.2f}mm",
                        (roi_start[0],
                         roi_start[1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0,255,0),
                        2)

    if not calibrated:
        cv2.putText(frame,
        "klik 2 titik kalibrasi dulu",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0,0,255),
        2)

    for p in calibration_points:
        cv2.circle(frame,p,5,(0,0,255),-1)

    cv2.imshow(
        "AutoMeasure Hybrid",
        frame)

    if cv2.waitKey(5)&0xFF==27:
        break

cap.release()
cv2.destroyAllWindows()
