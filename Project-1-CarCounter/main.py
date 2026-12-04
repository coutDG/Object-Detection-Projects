import numpy as np
from ultralytics import YOLO
import cv2
import cvzone
import argparse
from pathlib import Path
import torch
from sort import Sort

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true", help="Run without opening a window")
parser.add_argument("--frames", type=int, default=0, help="Frame limit; 0 runs the whole video")
args = parser.parse_args()
project_dir = Path(__file__).resolve().parent
root_dir = project_dir.parent
if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable. Run in the book-recommender-system environment.")

model = YOLO(str(root_dir / "yolo-weights" / "yolov8n.pt"))

classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"
              ]

mask = cv2.imread(str(project_dir / "mask.png"))
imgGraphics = cv2.imread(str(project_dir / "graphics.png"), cv2.IMREAD_UNCHANGED)
if mask is None:
    raise FileNotFoundError(f"Cannot read {project_dir / 'mask.png'}")
if imgGraphics is None:
    raise FileNotFoundError(f"Cannot read {project_dir / 'graphics.png'}")
if imgGraphics.ndim != 3 or imgGraphics.shape[2] != 4:
    raise ValueError("graphics.png must have an alpha channel (RGBA).")
cap = cv2.VideoCapture(str(root_dir / "Videos" / "cars.mp4"))
if not cap.isOpened():
    cap.release()
    raise RuntimeError("Cannot open Videos/cars.mp4")

# Tracking
tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

limits = [400, 297, 673, 297]
totalCount = []

frame_count = 0
while True:
    success, img = cap.read()
    if not success:
        break
    if mask.shape != img.shape:
        cap.release()
        raise ValueError(f"Mask shape {mask.shape} must match video frame {img.shape}")
    imgRegion = cv2.bitwise_and(img, mask)

    img = cvzone.overlayPNG(img, imgGraphics, (0, 0))
    results = model(imgRegion, stream=True, device=0, verbose=False)

    detections = np.empty((0, 5))

    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Bounding Box
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            # cv2.rectangle(img,(x1,y1),(x2,y2),(255,0,255),3)
            w, h = x2 - x1, y2 - y1

            # Confidence
            conf = float(box.conf[0])
            # Class Name
            cls = int(box.cls[0])
            currentClass = classNames[cls]

            if currentClass in {"car", "truck", "bus", "motorbike"} and conf > 0.3:
                # cvzone.putTextRect(img, f'{currentClass} {conf}', (max(0, x1), max(35, y1)),
                #                    scale=0.6, thickness=1, offset=3)
                # cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt=5)
                currentArray = np.array([x1, y1, x2, y2, conf])
                detections = np.vstack((detections, currentArray))

    resultsTracker = tracker.update(detections)

    cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 0, 255), 5)
    for result in resultsTracker:
        x1, y1, x2, y2, id = result
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        w, h = x2 - x1, y2 - y1
        cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt=2, colorR=(255, 0, 255))
        cvzone.putTextRect(img, f' {int(id)}', (max(0, x1), max(35, y1)),
                           scale=2, thickness=3, offset=10)

        cx, cy = x1 + w // 2, y1 + h // 2
        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)

        if limits[0] < cx < limits[2] and limits[1] - 15 < cy < limits[1] + 15:
            if totalCount.count(id) == 0:
                totalCount.append(id)
                cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 255, 0), 5)

    # cvzone.putTextRect(img, f' Count: {len(totalCount)}', (50, 50))
    cv2.putText(img,str(len(totalCount)),(255,100),cv2.FONT_HERSHEY_PLAIN,5,(50,50,255),8)

    frame_count += 1
    if frame_count == 1:
        print(f"GPU: {torch.cuda.get_device_name(0)} | YOLO device: {model.predictor.model.device}", flush=True)
    if not args.headless:
        cv2.imshow("Image - press Q to quit", img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    if args.frames and frame_count >= args.frames:
        break

cap.release()
cv2.destroyAllWindows()
print(f"Processed {frame_count} frames; counted {len(totalCount)} vehicles.", flush=True)
