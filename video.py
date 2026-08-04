import cv2
from ultralytics import YOLO
import screen_brightness_control as sbc

cap = cv2.VideoCapture(0)
model = YOLO("yolov8n-pose.pt")

is_slouching = False 

while True:
    ret, frame = cap.read()
    results = model(frame, stream=True)
    
    for r in results:
        frame = r.plot()
        
        if len(r.keypoints.xy) > 0:
            kpts = r.keypoints.xy[0]
            if int(kpts[1][1]) != 0 and int(kpts[5][1]) != 0:
                left_eye_y = int(kpts[1][1])
                left_shoulder_y = int(kpts[5][1])
                distance = left_shoulder_y - left_eye_y
                
                if distance < 175 and not is_slouching:
                    # You just started slouching. Dim the screen and update state.
                    sbc.set_brightness(0)
                    is_slouching = True
                    print("Slouch detected - Dimming screen")
                    
                elif distance >= 175 and is_slouching:
                    # You just sat back up. Restore brightness and update state.
                    sbc.set_brightness(100)
                    is_slouching = False
                    print("Posture corrected - Restoring brightness")

    cv2.imshow("Video", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()