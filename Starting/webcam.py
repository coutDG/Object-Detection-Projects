from ultralytics import YOLO
import cv2
import cvzone
import math
import argparse
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true", help="Run without a display window")
parser.add_argument("--frames", type=int, default=0, help="Stop after this many frames (0 = entire video)")
args = parser.parse_args()

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable. Use the book-recommender-system environment.")
print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA: {torch.version.cuda} | cuDNN: {torch.backends.cudnn.version()}", flush=True)

cap = cv2.VideoCapture("Videos/bikes.mp4")

model = YOLO("yolo-weights/yolov8n.pt")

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


frame_count = 0
inference_times = []
while True:
    success, img = cap.read()
    if not success:
        break
    results = model(img, stream=True, device=0, verbose=False)
    for r in results:
        inference_times.append(r.speed["inference"])
        if frame_count == 0:
            print(f"YOLO backend: {model.predictor.model.device} | Detection tensors: {r.boxes.data.device}", flush=True)
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            # cv2.rectangle(img, (x1,y1), (x2,y2) , (255,0,255), 3)

            w, h = x2 - x1, y2 - y1
            bbox = int(x1), int(y1), int(w), int(h)
            cvzone.cornerRect(img, bbox)

            conf = math.ceil((box.conf[0] * 100)) / 100
            
            cls = int(box.cls[0])
            cvzone.putTextRect(img, f"{classNames[cls]} {conf}", (max(0, x1), max(35, y1)), scale = 0.5)
            

    frame_count += 1
    cv2.putText(img, f"GPU: {torch.cuda.get_device_name(0)}", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(img, f"cuda:0 | Inference: {inference_times[-1]:.1f} ms", (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    if args.headless and frame_count == 1:
        cv2.imwrite("gpu-proof.jpg", img)
    if not args.headless:
        cv2.imshow("YOLO GPU - press Q to quit", img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    if args.frames and frame_count >= args.frames:
        break

cap.release()
cv2.destroyAllWindows()
if inference_times:
    timings = inference_times[1:] or inference_times
    print(f"Processed {frame_count} frames on cuda:0 | Mean inference (excluding warmup): {sum(timings) / len(timings):.1f} ms", flush=True)
