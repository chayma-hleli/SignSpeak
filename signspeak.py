
import cv2
import mediapipe as mp
import joblib
import pyttsx3
from collections import Counter, deque

# =====================================
# 1. LOAD MODEL
# =====================================

model = joblib.load("models/signspeak_model.pkl")

# =====================================
# 2. MEDIAPIPE SETUP
# =====================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# =====================================
# 3. OPEN PALM = SPACE
# =====================================

def is_open_palm(hand_landmarks):

    lm = hand_landmarks.landmark

    fingers_extended = (
        lm[8].y < lm[6].y and
        lm[12].y < lm[10].y and
        lm[16].y < lm[14].y and
        lm[20].y < lm[18].y
    )

    thumb_extended = abs(lm[4].x - lm[2].x) > 0.05

    return fingers_extended and thumb_extended


# =====================================
# 4. SPEAK FUNCTION
# =====================================

def speak_text(text):

    if not text.strip():
        print("No text to speak!")
        return

    try:
        # Create a fresh engine for every speech
        engine = pyttsx3.init()
        engine.setProperty("rate", 150)
        engine.say(text)
        engine.runAndWait()
        engine.stop()

        print("Speech completed!")

    except Exception as e:
        print("Speech error:", e)


# =====================================
# 5. VARIABLES
# =====================================

sentence = ""

predictions = deque(maxlen=8)

no_hand_frames = 0
space_frames = 0
space_latched = False

CONFIDENCE_THRESHOLD = 0.65
NO_HAND_LIMIT = 5
SPACE_LIMIT = 8
MIN_PREDICTIONS = 5


# =====================================
# 6. START WEBCAM
# =====================================

cap = cv2.VideoCapture(0)

print("SignSpeak started!")
print("--------------------------")
print("Open palm = SPACE")
print("T = Speak")
print("B = Delete last letter/space")
print("C = Clear all")
print("ESC = Exit")
print("--------------------------")


# =====================================
# 7. MAIN LOOP
# =====================================

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        print("Cannot access webcam")
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    current_prediction = None

    if results.multi_hand_landmarks:

        hand_landmarks = results.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        no_hand_frames = 0

        # -----------------------------
        # OPEN PALM = SPACE
        # -----------------------------

        if is_open_palm(hand_landmarks):

            space_frames += 1
            predictions.clear()

            current_prediction = "SPACE"

            cv2.putText(
                frame,
                "SPACE GESTURE",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            if space_frames >= SPACE_LIMIT and not space_latched:

                sentence += " "
                space_latched = True

                print("Space added!")

        else:

            space_frames = 0

            # -------------------------
            # LETTER RECOGNITION
            # -------------------------

            landmarks = []

            for point in hand_landmarks.landmark:

                landmarks.extend([
                    point.x,
                    point.y,
                    point.z
                ])

            prediction = model.predict([landmarks])[0]

            probabilities = model.predict_proba([landmarks])[0]

            confidence = max(probabilities)

            if confidence >= CONFIDENCE_THRESHOLD:

                current_prediction = str(prediction)

                predictions.append(current_prediction)

            cv2.putText(
                frame,
                f"Letter: {current_prediction or '...'}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

    else:

        # -----------------------------
        # HAND DISAPPEARED
        # -----------------------------

        no_hand_frames += 1

        space_frames = 0
        space_latched = False

        if no_hand_frames == NO_HAND_LIMIT and predictions:

            counts = Counter(predictions)

            letter, count = counts.most_common(1)[0]

            if count >= MIN_PREDICTIONS:

                sentence += letter

                print("Added:", letter)

            predictions.clear()


    # =================================
    # DISPLAY SENTENCE
    # =================================

    cv2.rectangle(
        frame,
        (0, 430),
        (640, 480),
        (30, 30, 30),
        -1
    )

    cv2.putText(
        frame,
        sentence[-35:],
        (10, 465),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.imshow("SignSpeak", frame)


    # =================================
    # KEYBOARD CONTROLS
    # =================================

    key = cv2.waitKey(1) & 0xFF

    if key == 27:

        break

    # SPEAK
    elif key in (ord('t'), ord('T')):

        speak_text(sentence)

    # DELETE LAST LETTER OR SPACE
    elif key in (ord('b'), ord('B'), 8, 127):

        if sentence:

            sentence = sentence[:-1]

            print("Last character deleted!")

        else:

            print("Sentence is already empty!")

    # CLEAR EVERYTHING
    elif key in (ord('c'), ord('C')):

        sentence = ""
        predictions.clear()

        print("Sentence cleared!")


# =====================================
# 8. CLOSE EVERYTHING
# =====================================

cap.release()
hands.close()
cv2.destroyAllWindows()

print("SignSpeak closed!")
