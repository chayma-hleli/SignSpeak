
import cv2
import mediapipe as mp
import csv
import os
import time

# Letter groups
groups = {
    1: ["A", "B", "C", "D", "E"],
    2: ["F", "G", "H", "I", "J"],
    3: ["K", "L", "M", "N", "O"],
    4: ["P", "Q", "R", "S", "T"],
    5: ["U", "V", "W", "X", "Y"],
    6: ["Z"]
}

# Choose group
group_number = int(input("Choose group (1-6): "))

if group_number not in groups:
    print("Invalid group!")
    exit()

letters = groups[group_number]

# Dataset configuration
DATASET_PATH = "dataset/asl_dataset.csv"
SAMPLES_PER_LETTER = 200
CAPTURE_INTERVAL = 3

os.makedirs("dataset", exist_ok=True)

# CSV file
file_exists = os.path.exists(DATASET_PATH)

csv_file = open(DATASET_PATH, "a", newline="")
writer = csv.writer(csv_file)

if not file_exists:
    header = [f"x{i}" for i in range(63)] + ["label"]
    writer.writerow(header)

# MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Webcam
cap = cv2.VideoCapture(0)

active_label = None
sample_count = 0
frame_count = 0

print("\nLetters in this group:", letters)
print("Press the letter key to start collecting.")
print("Press Q to quit.\n")

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    landmarks = None

    if results.multi_hand_landmarks:

        hand = results.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

        landmarks = []

        for point in hand.landmark:
            landmarks.extend([
                point.x,
                point.y,
                point.z
            ])

    # Keyboard
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    if key != 255:
        pressed = chr(key).upper()

        if pressed in letters:
            active_label = pressed
            sample_count = 0
            frame_count = 0
            print(f"\nCollecting letter {active_label}...")

    # Collect samples
    if active_label and landmarks:

        frame_count += 1

        if frame_count % CAPTURE_INTERVAL == 0:

            writer.writerow(landmarks + [active_label])
            csv_file.flush()

            sample_count += 1

            if sample_count >= SAMPLES_PER_LETTER:

                print(f"{active_label}: {sample_count} samples saved!")

                active_label = None
                sample_count = 0

    # Display information
    cv2.putText(
        frame,
        f"Letter: {active_label if active_label else 'Waiting'}",
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Samples: {sample_count}/{SAMPLES_PER_LETTER}",
        (10, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow("SignSpeak - Data Collection", frame)

cap.release()
hands.close()
csv_file.close()
cv2.destroyAllWindows()
