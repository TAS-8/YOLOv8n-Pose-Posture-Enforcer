# Posture Enforcer 🛡️

An automated, hardware-optimized computer vision pipeline that acts as an environmental friction system to correct poor desk posture without relying on user willpower.

## The Problem
Poor posture at a desk leads to physical body pain and accelerated fatigue. This fatigue directly diminishes motivation and drive to work. Existing solutions, like timers or "sit up" alarm apps, fail because they rely on the user's willpower to correct themselves—and willpower is the first thing to deplete when fatigued.

## The Hypothesis
By building a localized environmental friction system, we can bypass willpower entirely. Instead of a notification, this backend script uses a lightweight pose-estimation model to detect slouching and automatically applies digital friction (an 85% opacity black overlay on the screen). The user is physically forced to sit up in order to see their screen and continue working.

## Backend Architecture Pipeline

The application runs entirely in the background as a headless script to minimize CPU overhead. It utilizes `OpenCV` for frame extraction, `Ultralytics YOLOv8-pose` for spatial landmark mapping, and Python's built-in `tkinter` to actuate the OS-level screen overlay.

```mermaid
graph TD
    A[Local Webcam Feed] -->|Extracts frame| B(Python Frame Extractor)
    B --> C{YOLO-Pose Detection Model}
    C -->|Extracts coordinate data| D[Calculate Eye-to-Shoulder Distance]
    D --> E{Is distance < threshold?}
    E -->|Yes: Slouching detected| F[Debounce Timer: > 3 Seconds?]
    F -->|Yes| G[Trigger Tkinter: 85% Screen Obscurity]
    F -->|No| A
    E -->|No: Upright posture| H[Trigger Tkinter: 0% Opacity]
    G -->|Loop continuously| A
    H -->|Loop continuously| A