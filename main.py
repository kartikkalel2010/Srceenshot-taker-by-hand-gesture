import cv2
import mediapipe as mp
import numpy as np
import time

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

# Webcam setup
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Cooldown for screenshot so it saves only once per OK gesture
last_screenshot_time = 0
screenshot_cooldown = 2  # seconds


def count_fingers(hand_landmarks):
    tip_ids = [8, 12, 16, 20]  # Index, middle, ring, pinky tips
    fingers = []

    # Thumb
    if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Fingers
    for tip_id in tip_ids:
        fingers.append(int(hand_landmarks.landmark[tip_id].y < hand_landmarks.landmark[tip_id - 2].y))

    return fingers, sum(fingers)


def distance(point1, point2):
    return np.sqrt((point1.x - point2.x) ** 2 + (point1.y - point2.y) ** 2 + (point1.z - point2.z) ** 2)


while True:
    success, img = cap.read()
    if not success:
        continue

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    gesture_text = ""

    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        fingers, total = count_fingers(hand_landmarks)

        # Display finger count and individual finger status
        cv2.putText(img, f"Fingers: {total}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
        for i, finger in enumerate(fingers):
            status = "Up" if finger == 1 else "Down"
            cv2.putText(img, f"{finger_names[i]}: {status}", (10, 110 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 0, 0), 2)

        # Gesture recognition and action
        # Fist: All fingers down (pause or stop)
        if total == 0:
            gesture_text = "Gesture: Fist (Pause)"

        # Peace sign: index and middle fingers up only
        elif fingers[1] == 1 and fingers[2] == 1 and fingers[0] == 0 and fingers[3] == 0 and fingers[4] == 0:
            gesture_text = "Gesture: Peace Sign"

        # Thumbs up: thumb up only
        elif fingers[0] == 1 and fingers[1] == 0 and fingers[2] == 0 and fingers[3] == 0 and fingers[4] == 0:
            gesture_text = "Gesture: Thumbs Up"

        else:
            # OK sign: thumb and index fingertips close together
            dist = distance(hand_landmarks.landmark[4], hand_landmarks.landmark[8])
            if dist < 0.05:
                gesture_text = "Gesture: OK (Screenshot)"
                current_time = time.time()
                # Save screenshot only if cooldown over
                if current_time - last_screenshot_time > screenshot_cooldown:
                    cv2.imwrite(f"screenshot_{int(current_time)}.png", img)
                    last_screenshot_time = current_time

        # Display gesture text
        if gesture_text:
            cv2.putText(img, gesture_text, (10, 280), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # Show instructions
    cv2.putText(img, "Press 'q' to quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("Hand Gesture Recognition", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
