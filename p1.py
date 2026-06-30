import cv2
import mediapipe as mp
import pyautogui
import math
import time

pyautogui.FAILSAFE = False

cap = cv2.VideoCapture(0)

# camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.75, min_tracking_confidence=0.75)
mp_draw = mp.solutions.drawing_utils

screen_w, screen_h = pyautogui.size()

# ─── PADDING FOR PERFECT CORNERS ───
x_reduction = 100 
y_reduction = 160 

plocX, plocY = 0, 0
clocX, clocY = 0, 0
smoothening = 4
prev_y = 0
is_dragging = False
screenshot_count = 1

last_left_click_time   = 0
last_right_click_time  = 0
last_double_click_time = 0
last_screenshot_time   = 0
CLICK_COOLDOWN      = 0.5
SCREENSHOT_COOLDOWN = 2.0


def fingers_up(lm):
    pairs = [(8, 6), (12, 10), (16, 14), (20, 18)]
    return [1 if lm[tip][1] < lm[pip][1] else 0 for tip, pip in pairs]


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    
    cv2.rectangle(frame, (x_reduction, y_reduction), (w - x_reduction, h - y_reduction), (0, 255, 0), 2)
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            lm = {}
            for id, landmark in enumerate(hand_landmarks.landmark):
                lm[id] = (int(landmark.x * w), int(landmark.y * h))

            if len(lm) < 21:
                continue

            fu = fingers_up(lm)  
            idx, mid, rng, pnk = fu
            now = time.time()

            index_pt  = lm[8]
            middle_pt = lm[12]
            thumb_pt  = lm[4]
            ring_pt   = lm[16]
            pinky_pt  = lm[20]

            if not (idx == 1 and mid == 1 and rng == 1 and pnk == 0):
                if is_dragging:
                    pyautogui.mouseUp()
                    is_dragging = False

            #  SCREENSHOT 
            if idx == 1 and mid == 1 and rng == 1 and pnk == 1:
                if (now - last_screenshot_time) > SCREENSHOT_COOLDOWN:
                    cv2.putText(frame, "Taking Screenshot!", (50, 170),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
                    cv2.imshow('AI Virtual Mouse', frame)
                    cv2.waitKey(10)
                    ss = pyautogui.screenshot()
                    filename = f"screenshot_{screenshot_count}.png"
                    ss.save(filename)
                    print(f"[Screenshot] Saved: {filename}")
                    screenshot_count += 1
                    last_screenshot_time = now
                else:
                    remaining = round(SCREENSHOT_COOLDOWN - (now - last_screenshot_time), 1)
                    cv2.putText(frame, f"Open Palm - wait {remaining}s", (50, 170),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                continue  

            #  DRAG & DROP
            if idx == 1 and mid == 1 and rng == 1 and pnk == 0:
                if not is_dragging:
                    pyautogui.mouseDown()
                    is_dragging = True
                
                box_w = w - (2 * x_reduction)
                box_h = h - (2 * y_reduction)
                norm_x = max(0.0, min(1.0, (index_pt[0] - x_reduction) / box_w))
                norm_y = max(0.0, min(1.0, (index_pt[1] - y_reduction) / box_h))
                
                sm_x = int(norm_x * screen_w)
                sm_y = int(norm_y * screen_h)
                
                clocX = plocX + (sm_x - plocX) / smoothening
                clocY = plocY + (sm_y - plocY) / smoothening
                pyautogui.moveTo(clocX, clocY)
                plocX, plocY = clocX, clocY
                
                cv2.putText(frame, "Dragging...", (50, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                continue

            #  SCROLL & LEFT CLICK 
            if idx == 1 and mid == 1 and rng == 0 and pnk == 0:
                finger_spread = dist(index_pt, middle_pt)

                if finger_spread > 45:  
                    if prev_y != 0:
                        delta = prev_y - index_pt[1]
                        if delta > 15:
                            pyautogui.scroll(20)
                            cv2.putText(frame, "Scroll Up", (50, 130),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                        elif delta < -15:
                            pyautogui.scroll(-20)
                            cv2.putText(frame, "Scroll Down", (50, 130),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    prev_y = index_pt[1]
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    continue

                else:  # Left Click Mode
                    prev_y = 0
                    if finger_spread < 35 and (now - last_left_click_time) > CLICK_COOLDOWN:
                        pyautogui.click()
                        last_left_click_time = now
                        cv2.putText(frame, "Left Click!", (50, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    else:
                        cv2.putText(frame, "Left Click Ready", (50, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 0), 1)
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    continue

            prev_y = 0  

            #  RIGHT CLICK 
            if idx == 0 and mid == 1 and rng == 0 and pnk == 0:
                if (now - last_right_click_time) > CLICK_COOLDOWN:
                    pyautogui.rightClick()
                    last_right_click_time = now
                cv2.putText(frame, "Right Click!", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                continue

            #  DOUBLE CLICK 
            if idx == 1 and mid == 0 and rng == 0 and pnk == 1:
                if (now - last_double_click_time) > CLICK_COOLDOWN:
                    pyautogui.doubleClick()
                    last_double_click_time = now
                cv2.putText(frame, "Double Click!", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                continue

            #  CURSOR MOVE 
            if idx == 1 and mid == 0 and rng == 0 and pnk == 0:
                box_w = w - (2 * x_reduction)
                box_h = h - (2 * y_reduction)
                
                norm_x = (index_pt[0] - x_reduction) / box_w
                norm_y = (index_pt[1] - y_reduction) / box_h
                
                norm_x = max(0.0, min(1.0, norm_x))
                norm_y = max(0.0, min(1.0, norm_y))
                
                sm_x = int(norm_x * screen_w)
                sm_y = int(norm_y * screen_h)
                
                clocX = plocX + (sm_x - plocX) / smoothening
                clocY = plocY + (sm_y - plocY) / smoothening
                pyautogui.moveTo(clocX, clocY)
                plocX, plocY = clocX, clocY
                cv2.circle(frame, index_pt, 10, (255, 0, 0), cv2.FILLED)
                cv2.putText(frame, "Move", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    #  HUD Guide 
    guide = [
        "-- GESTURES --",
        "1. Index finger      = Move",
        "2. Tips close  = L-Click",
        "3. Tips spread = Scroll",
        "4. Middle only   = R-Click",
        "5. Index+Pinky   = Dbl-Click",
        "6. Three fingers up  = Drag",
        "7. All five fingers     = Screenshot",
    ]
    
    cv2.rectangle(frame, (w - 325, 5), (w - 5, 245), (240, 240, 240), cv2.FILLED) 
    cv2.rectangle(frame, (w - 325, 5), (w - 5, 245), (100, 100, 100), 1)         

    for i, line in enumerate(guide):
        color = (0, 0, 200) if i == 0 else (40, 40, 40)
        font_weight = 2 if i == 0 else 1
        
        cv2.putText(frame, line, (w - 310, 30 + i * 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, font_weight)

    cv2.imshow('AI Virtual Mouse', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()