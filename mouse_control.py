import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import math
import time

# ---------------- SETTINGS ----------------
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

screen_w, screen_h = pyautogui.size()

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

cv2.namedWindow("Gesture Mouse", cv2.WINDOW_NORMAL)

# ---------------- MEDIAPIPE ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# ---------------- VARIABLES ----------------
prev_x, prev_y = 0, 0
smooth = 5

last_click = 0
last_right_click = 0
click_delay = 0.7

dragging = False

# ---------------- MAIN LOOP ----------------
while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            lm = hand.landmark

            def finger_up(tip, pip):
                return lm[tip].y < lm[pip].y

            index_up = finger_up(8, 6)
            middle_up = finger_up(12, 10)
            ring_up = finger_up(16, 14)
            pinky_up = finger_up(20, 18)

            ix, iy = int(lm[8].x * w), int(lm[8].y * h)
            tx, ty = int(lm[4].x * w), int(lm[4].y * h)
            mx, my = int(lm[12].x * w), int(lm[12].y * h)

            # ---------------- MOVE MOUSE ----------------
            sx = np.interp(ix, (0, w), (0, screen_w))
            sy = np.interp(iy, (0, h), (0, screen_h))

            cx = prev_x + (sx - prev_x) / smooth
            cy = prev_y + (sy - prev_y) / smooth
            pyautogui.moveTo(cx, cy)
            prev_x, prev_y = cx, cy

            # ---------------- LEFT CLICK (Thumb + Index) ----------------
            if math.hypot(tx - ix, ty - iy) < 30:
                if time.time() - last_click > click_delay:
                    pyautogui.click()
                    last_click = time.time()

            # ---------------- RIGHT CLICK (Thumb + Middle) ----------------
            if math.hypot(tx - mx, ty - my) < 30:
                if time.time() - last_right_click > click_delay:
                    pyautogui.rightClick()
                    last_right_click = time.time()

            # ---------------- SCROLL (Index + Middle UP) ----------------
            if index_up and middle_up and not ring_up:
                pyautogui.scroll(40 if iy < h//2 else -40)

            # ---------------- DRAG (FIST HOLD) ----------------
            if not index_up and not middle_up and not ring_up and not pinky_up:
                if not dragging:
                    pyautogui.mouseDown()
                    dragging = True
            else:
                if dragging:
                    pyautogui.mouseUp()
                    dragging = False

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    # ---------------- INFO PANEL ----------------
    cv2.rectangle(frame, (10, 10), (420, 170), (0, 0, 0), -1)
    cv2.putText(frame, "Index : Move Cursor", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, "Thumb+Index : Left Click", (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, "Thumb+Middle : Right Click", (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, "Index+Middle : Scroll", (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, "Fist Hold : Drag", (20, 135),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, "ESC : Exit", (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Gesture Mouse", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
