import cv2
import mediapipe as mp
import pyautogui
import math
import numpy as np
import sys

# --- CONFIGURATION ---
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False

cam_width, cam_height = 640, 480
screen_width, screen_height = pyautogui.size()
smooth_factor = 7
frame_r = 100

# HYSTERESIS SETTINGS (The "Sticky Click" Fix)
click_start_dist = 30  # Pinch closer than this to CLICK
click_stop_dist = 60   # Pull apart further than this to RELEASE

# Setup Camera
cap = cv2.VideoCapture(0)
cap.set(3, cam_width)
cap.set(4, cam_height)

# Setup MediaPipe
from mediapipe.python.solutions import hands as mp_hands
from mediapipe.python.solutions import drawing_utils as mp_draw

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# State Variables
prev_screen_x, prev_screen_y = 0, 0
curr_screen_x, curr_screen_y = 0, 0
clicking = False
last_volume_y = 0  # To track vertical movement for volume

print("NeuroLink v2.0 Active.")
print("   - INDEX UP: Move Mouse")
print("   - PINCH (Index+Thumb): Click & Drag")
print("   - PINKY UP: Volume Control Mode")

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    
    # Draw Magic Box
    cv2.rectangle(img, (frame_r, frame_r), (cam_width - frame_r, cam_height - frame_r), (255, 0, 255), 2)
    
    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_lms, mp_hands.HAND_CONNECTIONS)
            
            # --- GET LANDMARKS ---
            # Index(8), Thumb(4), Pinky Tip(20), Pinky MCP(17)
            # We use MCP (Knuckle) to check if pinky is raised efficiently
            lm_list = hand_lms.landmark
            
            index_x = int(lm_list[8].x * cam_width)
            index_y = int(lm_list[8].y * cam_height)
            thumb_x = int(lm_list[4].x * cam_width)
            thumb_y = int(lm_list[4].y * cam_height)
            
            pinky_tip_y = int(lm_list[20].y * cam_height)
            pinky_mcp_y = int(lm_list[17].y * cam_height)
            
            # Distance for click
            distance = math.hypot(index_x - thumb_x, index_y - thumb_y)

            # --- MODE 1: VOLUME CONTROL (If Pinky is UP) ---
            # Logic: If Pinky Tip is higher (smaller y value) than Pinky Knuckle
            if pinky_tip_y < pinky_mcp_y - 20: 
                cv2.putText(img, "VOLUME MODE", (50, 50), cv2.FONT_HERSHEY_PLAIN, 3, (0, 255, 255), 3)
                
                # Use the Index Finger's Y position to control volume
                # If hand moves UP significantly
                if index_y < last_volume_y - 10:
                    pyautogui.press('volumeup')
                    last_volume_y = index_y
                # If hand moves DOWN significantly
                elif index_y > last_volume_y + 10:
                    pyautogui.press('volumedown')
                    last_volume_y = index_y
                
                # Update tracker if stable
                else:
                    last_volume_y = index_y

            # --- MODE 2: MOUSE CONTROL (Standard) ---
            else:
                # 1. Move Mouse
                x3 = np.interp(index_x, (frame_r, cam_width - frame_r), (0, screen_width))
                y3 = np.interp(index_y, (frame_r, cam_height - frame_r), (0, screen_height))

                curr_screen_x = prev_screen_x + (x3 - prev_screen_x) / smooth_factor
                curr_screen_y = prev_screen_y + (y3 - prev_screen_y) / smooth_factor

                pyautogui.moveTo(curr_screen_x, curr_screen_y)
                prev_screen_x, prev_screen_y = curr_screen_x, curr_screen_y

                # 2. HYSTERESIS CLICK LOGIC
                # If currently clicking, we only release if distance > STOP_DIST
                if clicking:
                    if distance > click_stop_dist:
                        pyautogui.mouseUp()
                        clicking = False
                        cv2.circle(img, (index_x, index_y), 15, (0, 0, 255), cv2.FILLED)
                    else:
                        # Still holding click
                        cv2.circle(img, (index_x, index_y), 15, (0, 255, 0), cv2.FILLED)
                
                # If NOT clicking, we only click if distance < START_DIST
                else:
                    if distance < click_start_dist:
                        pyautogui.mouseDown()
                        clicking = True
                        cv2.circle(img, (index_x, index_y), 15, (0, 255, 0), cv2.FILLED)
                    else:
                        cv2.circle(img, (index_x, index_y), 15, (0, 0, 255), cv2.FILLED)

    cv2.imshow("NeuroLink v2.0", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()