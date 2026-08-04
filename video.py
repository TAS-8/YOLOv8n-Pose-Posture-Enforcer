import cv2
from ultralytics import YOLO
import time
import tkinter as tk

# The UI Overlay
root = tk.Tk()
root.overrideredirect(True) # Removes window borders and close buttons
root.geometry(f"{root.winfo_screenwidth()}x{root.winfo_screenheight()}+0+0")
root.attributes('-alpha', 0.0) # 0.0 is invisible, 1.0 is pitch black
root.attributes('-topmost', True) # Forces it above all other apps
root.configure(bg='black')
root.update() # Render the initial invisible window

# The Vision Pipeline
cap = cv2.VideoCapture(0)
model = YOLO("yolov8n-pose.pt")

# State & Timers
is_slouching = False 
slouch_start_time = None
delay_seconds = 3.0 # Must slouch continuously for 3 seconds to trigger

while True:
    ret, frame = cap.read()
    results = model(frame, stream=True)
    
    for r in results:
        frame = r.plot()
        
        if len(r.keypoints.xy) > 0:
            kpts = r.keypoints.xy[0]
            if int(kpts[1][1]) != 0 and int(kpts[5][1]) != 0:
                distance = int(kpts[5][1]) - int(kpts[1][1])
                
                # Debounce Logic
                if distance < 175:
                    if slouch_start_time is None:
                        # Start the timer the moment a slouch is detected
                        slouch_start_time = time.time() 
                        
                    elif (time.time() - slouch_start_time) > delay_seconds and not is_slouching:
                        # 3 seconds have passed -> Obscure the screen.
                        root.attributes('-alpha', 0.85) 
                        is_slouching = True
                        print("Slouch confirmed - Obscuring screen")
                else:
                    # Posture is good. Reset the timer instantly.
                    slouch_start_time = None 
                    
                    if is_slouching:
                        # Clear the screen.
                        root.attributes('-alpha', 0.0) 
                        is_slouching = False
                        print("Posture corrected - Restoring screen")

    cv2.imshow("Video", frame)
    root.update() # Keep the tkinter window listening
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()