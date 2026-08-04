import cv2
from ultralytics import YOLO

cap=cv2.VideoCapture(0)
model=YOLO("yolov8n-pose.pt")

while True:
    ret,frame=cap.read()
    results=model(frame,stream=True)

    for r in results:
        frame=r.plot()
        # Check if the array has detections
        if len(r.keypoints.xy) > 0:
            # Grab the keypoints for the first person in the frame
            kpts = r.keypoints.xy[0]
            
            # YOLO returns 0 if a body part is off-camera. Check that both are visible.
            if int(kpts[1][1]) != 0 and int(kpts[5][1]) != 0:
                # Extract the Y-coordinates (converting tensors to integers for readability)
                left_eye_y = int(kpts[1][1])
                left_shoulder_y = int(kpts[5][1])
                
                # Calculate the vertical drop
                distance = left_shoulder_y - left_eye_y
                
                print(f"Current Distance: {distance}")

    cv2.imshow("Video", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()