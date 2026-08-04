import cv2
from ultralytics import YOLO
cap=cv2.VideoCapture(0)
model=YOLO("yolov8n-pose.pt")
while True:
    ret,frame=cap.read()
    results=model(frame,stream=True)
    for r in results:
        frame=r.plot()
    cv2.imshow("Video", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()