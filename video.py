import cv2
from ultralytics import YOLO
import time
import tkinter as tk

root = tk.Tk()
root.overrideredirect(True)
root.geometry(f"{root.winfo_screenwidth()}x{root.winfo_screenheight()}+0+0")
root.attributes('-alpha', 0.0) 
root.attributes('-topmost', True) 
root.configure(bg='black')
root.update() 

cap = cv2.VideoCapture(0)
model = YOLO("yolov8n-pose.pt")

is_slouching = False 
slouch_start_time = None
delay_seconds = 3.0 

print("Posture Enforcer running...")
print("Press Ctrl+C in the terminal to stop.")

try:
    while True:
        ret, frame = cap.read()
        results = model(frame, stream=True)
        
        for r in results:
            if len(r.keypoints.xy) > 0:
                kpts = r.keypoints.xy[0]
                if int(kpts[1][1]) != 0 and int(kpts[5][1]) != 0:
                    distance = int(kpts[5][1]) - int(kpts[1][1])
                    
                    if distance < 175:
                        if slouch_start_time is None:
                            slouch_start_time = time.time() 
                            
                        elif (time.time() - slouch_start_time) > delay_seconds and not is_slouching:
                            root.attributes('-alpha', 0.85) 
                            is_slouching = True
                    else:
                        slouch_start_time = None 
                        if is_slouching:
                            root.attributes('-alpha', 0.0) 
                            is_slouching = False
                            
        root.update() 
        
except KeyboardInterrupt:
    print("\nShutting down Posture Enforcer...")

finally:
    cap.release()