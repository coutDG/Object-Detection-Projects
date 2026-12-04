from ultralytics import YOLO
import cv2

model = YOLO('yolo-weights/yolov8n.pt')
results = model("Images/3.png")  
annotated = results[0].plot()    
cv2.imshow("Result", annotated)
cv2.waitKey(0)                 
cv2.destroyAllWindows()
