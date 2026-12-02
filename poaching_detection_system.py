"""Flag the frames of a video where a gunshot is heard while a person is visible.

The audio track is cut into 1-second windows. YAMNet turns each window into an
embedding, and a small dense classifier labels it gunshot or background. YOLO11n
finds people in every frame. A frame with a person during a gunshot window is saved
as a HIGH RISK alert, and a frame in a gunshot window with no person as a GUNSHOT
DETECTED alert, both in <output-dir>/alerts/.

Usage:
    python poaching_detection_system.py [--input input.mp4] [--output-dir output] [--no-display]
"""

import argparse
import os
import subprocess
from typing import NamedTuple

import cv2
import joblib
import librosa
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from tensorflow.keras import layers, models
from ultralytics import YOLO

MODEL_DIR = "models"
SAMPLE_RATE = 16000  # YAMNet expects 16 kHz mono audio


class Models(NamedTuple):
    yolo: object
    gunshot: object
    label_encoder: object
    yamnet: object


def load_models():
    yolo_model = YOLO(os.path.join(MODEL_DIR, "yolo11n.pt"))

    gunshot_model = models.Sequential([
        layers.Input(shape=(1024,)),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),

        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),

        layers.Dense(2, activation='softmax')
    ])
    gunshot_model.load_weights(os.path.join(MODEL_DIR, "gunshot_detection_model_sliding.h5"))

    label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
    yamnet_model = hub.load("https://tfhub.dev/google/yamnet/1")

    return Models(yolo_model, gunshot_model, label_encoder, yamnet_model)


def extract_audio(video_path, audio_path):
    """Write the video's audio track as 16 kHz mono WAV, and stop with a message if ffmpeg fails."""

    command = [
        "ffmpeg",
        "-y",
        "-i", video_path,
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        audio_path
    ]

    try:
        subprocess.run(command, check=True, capture_output=True)
    except FileNotFoundError:
        raise SystemExit("ffmpeg was not found on PATH. Install it first (see requirements.txt).")
    except subprocess.CalledProcessError as error:
        lines = error.stderr.decode(errors="replace").strip().splitlines()
        reason = lines[-1] if lines else "unknown error"
        raise SystemExit(f"ffmpeg could not extract the audio of {video_path}: {reason}")

    return audio_path


def audio_window_index(frame_index, fps):
    """The 1-second audio window that plays during a frame, from the frame's timestamp."""
    return int(frame_index / fps)


def predict_gunshot(audio_segment, loaded):

    scores, embeddings, spectrogram = loaded.yamnet(audio_segment)
    embedding = tf.reduce_mean(embeddings, axis=0).numpy()
    embedding = embedding.reshape(1, -1)

    pred = loaded.gunshot.predict(embedding, verbose=0)
    label = loaded.label_encoder.inverse_transform([np.argmax(pred)])

    return label[0]


def process_video(video_path, loaded, output_dir="output", display=True):

    alert_dir = os.path.join(output_dir, "alerts")
    os.makedirs(alert_dir, exist_ok=True)

    audio_path = extract_audio(video_path, os.path.join(output_dir, "temp_audio.wav"))
    audio, sr = librosa.load(audio_path, sr=SAMPLE_RATE)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open the video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        raise SystemExit(f"Could not read the frame rate of {video_path}")

    window_size = int(sr * 1)
    frame_count = 0
    current_window = -1
    gunshot_flag = False
    saved = {"high_risk": 0, "gunshot": 0}

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        human_detected = False
        results = loaded.yolo(frame, verbose=False)

        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])
                if cls == 0:
                    human_detected = True
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    cv2.rectangle(frame,
                                  (x1, y1),
                                  (x2, y2),
                                  (0,255,0),
                                  2)

                    cv2.putText(frame,
                                "Human",
                                (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0,255,0),
                                2)

        # Classify the audio window that plays during this frame, once per window, so the
        # audio stays aligned with the video at any frame rate.
        window = audio_window_index(frame_count, fps)
        if window != current_window:
            current_window = window
            audio_segment = audio[window * window_size:(window + 1) * window_size]

            if len(audio_segment) == window_size:
                gunshot_flag = predict_gunshot(audio_segment, loaded) == "gunshot"
            else:
                gunshot_flag = False  # a partial last window is not classified

        if human_detected and gunshot_flag:
            cv2.putText(frame,
                        "HIGH RISK: HUMAN + GUNSHOT",
                        (40,60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0,0,255),
                        3)

            cv2.imwrite(os.path.join(alert_dir, f"high_risk_{frame_count}.jpg"), frame)
            saved["high_risk"] += 1

        elif gunshot_flag:

            cv2.putText(frame,
                        "GUNSHOT DETECTED",
                        (40,60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0,165,255),
                        3)

            cv2.imwrite(os.path.join(alert_dir, f"gunshot_{frame_count}.jpg"), frame)
            saved["gunshot"] += 1

        elif human_detected:

            cv2.putText(frame,
                        "HUMAN DETECTED",
                        (40,60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (255,255,0),
                        2)

        if display:
            cv2.imshow("Poaching Detection System", frame)

            if cv2.waitKey(1) & 0xFF == 27:  # Esc stops early
                break

        frame_count += 1

    cap.release()
    if display:
        cv2.destroyAllWindows()

    print(f"{frame_count} frames processed: {saved['high_risk']} high-risk and "
          f"{saved['gunshot']} gunshot-only frames saved to {alert_dir}")
    return saved


def main():
    parser = argparse.ArgumentParser(
        description="Flag the frames of a video where a gunshot is heard while a person is visible.")
    parser.add_argument("--input", default="input.mp4",
                        help="video file to analyze (default: input.mp4)")
    parser.add_argument("--output-dir", default="output",
                        help="folder for the extracted audio and the alert frames (default: output)")
    parser.add_argument("--no-display", action="store_true",
                        help="do not open a preview window (for servers and containers)")
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        raise SystemExit(f"Input video not found: {args.input}")

    process_video(args.input, load_models(), args.output_dir, display=not args.no_display)


if __name__ == "__main__":
    main()
