# SignSpeak 🤟

**SignSpeak** is a real-time sign language recognition project using Computer Vision and Machine Learning.

## Features
- Real-time hand detection using MediaPipe.
- Recognition of ASL alphabet letters (A–Z).
- Converts recognized letters into words and sentences.
- Custom open-palm gesture for adding spaces.
- Text-to-Speech to read the generated sentence aloud.
- Delete the last character or clear the entire sentence.

## Technologies
- Python
- OpenCV
- MediaPipe
- Scikit-learn
- Random Forest
- Pyttsx3

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd SignSpeak
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the project

```bash
python signspeak.py
```

Make sure your webcam and speakers are working.

## Keyboard Controls

| Key | Action |
|---|---|
| T | Speak sentence |
| B | Delete last character |
| C | Clear sentence |
| ESC | Exit |

## Project Structure

```text
SignSpeak/
├── dataset/
├── models/
├── collect_data.py
├── hand_detection.py
├── test_model.py
├── train_model.py
├── signspeak.py
└── requirements.txt
```

## Author
Developed as a Computer Vision and Machine Learning project.
