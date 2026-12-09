
import cv2
import mediapipe as mp
import csv
import os

# ==============================
# 1. LETTER GROUPS
# ==============================

groups = {
    1: ["A", "B", "C", "D", "E"],
    2: ["F", "G", "H", "I", "J"],
    3: ["K", "L", "M", "N", "O"],
    4: ["P", "Q", "R", "S", "T"],
    5: ["U", "V", "W", "X", "Y"],
    6: ["Z"]
}

group_number = int(input("Choose group (1-6): "))

if group_number not in groups:
    print("Invalid group!")
    exit()

letters = groups[group_number]

# ==============================
# 2. CONFIGURATION
# ==============================

DATASET_PATH = "dataset/asl_dataset.csv"

SAMPLES_PER_LETTER = 200
CAPTURE_INTERVAL = 5

os.makedirs("dataset", exist_ok=True)

# ==============================
# 3. CSV FILE
# ==============================

file_exists = os.path.exists(DATASET_PATH)

csv_file = open(DATASET_PATH, "a", newline="")
writer = csv.writer(csv_file)

if not file_exists:
    header = [f"x{i}" for i in range(63)] + ["label"]
    writer.writerow(header)

# ==============================
# 4. MEDIAPIPE
# ==============================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ==============================
# 5. WEBCAM
# ==============================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam!")
    csv_file.close()
    hands.close()
    exit()

active_label = None
sample_count = 0
frame_count = 0

print("\nLetters:", letters)
print("Press a letter key to start collecting.")
print("Press ESC to quit.")

# ==============================
# 6. MAIN LOOP
# ==============================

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

    # ==============================
    # 7. KEYBOARD CONTROLS
    # ==============================

    key = cv2.waitKey(1) & 0xFF

    # ESC to quit
    if key == 27:
        break

    # Select letter
    if key != 255:

        try:
            pressed = chr(key).upper()
        except ValueError:
            pressed = ""

        if pressed in letters:

            if active_label is None:

                active_label = pressed
                sample_count = 0
                frame_count = 0

                print(f"\nCollecting {active_label}...")

            elif pressed != active_label:

                print("Finish the current letter first!")

    # ==============================
    # 8. COLLECT DATA
    # ==============================

    if active_label is not None:

        if landmarks is not None:

            frame_count += 1

            if frame_count >= CAPTURE_INTERVAL:

                writer.writerow(
                    landmarks + [active_label]
                )

                csv_file.flush()

                sample_count += 1
                frame_count = 0

                if sample_count >= SAMPLES_PER_LETTER:

                    print(
                        f"{active_label}: "
                        f"{sample_count} samples saved!"
                    )

                    active_label = None
                    sample_count = 0
                    frame_count = 0

        else:
            frame_count = 0

    # ==============================
    # 9. DISPLAY
    # ==============================

    display_label = (
        active_label if active_label else "Waiting"
    )

    cv2.putText(
        frame,
        f"Letter: {display_label}",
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

    cv2.putText(
        frame,
        "ESC = Quit",
        (10, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2
    )

    cv2.imshow(
        "SignSpeak - Data Collection",
        frame
    )

# ==============================
# 10. CLEANUP
# ==============================

cap.release()
hands.close()
csv_file.close()

cv2.destroyAllWindows()

print("\nData collection stopped.")
print("Dataset saved successfully!")
