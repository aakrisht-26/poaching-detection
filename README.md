# Poaching Detection from Video: Gunshot Audio plus Person Detection

This project flags the moments in a video where a gunshot is heard while a person is visible, as a prototype for anti-poaching monitoring in protected areas. It combines an audio classifier (YAMNet embeddings and a small dense network) with a person detector (YOLO11n).

## How it works

1. **Audio.** ffmpeg extracts the video's audio track at 16 kHz mono. Each 1-second window goes through YAMNet, a model pretrained on AudioSet, whose 1024-dimensional embeddings are averaged and classified as gunshot or background by a fully connected network (Dense 512, 256 and 128, with batch normalization and dropout).
2. **Video.** YOLO11n, with its COCO weights, finds people in every frame.
3. **Decision.** Each frame is matched to the audio window that plays at its timestamp:
   - a person during a gunshot window: **HIGH RISK: HUMAN + GUNSHOT**, saved as `output/alerts/high_risk_<frame>.jpg`
   - a gunshot window with no person: **GUNSHOT DETECTED**, saved as `output/alerts/gunshot_<frame>.jpg`
   - a person with no gunshot: **HUMAN DETECTED**, shown in the preview window only

## Sample output

The repository includes a sample clip, `input.mp4` (about 20 seconds), and the frames the pipeline flagged on it in [`output/alerts/`](output/alerts): 67 high-risk frames and 49 gunshot-only frames. They were saved by an earlier version of the script; the current version aligns the audio with the video more precisely, so a new run can flag slightly different frames.

## Quickstart

You need Python 3.10 to 3.12 and ffmpeg on your PATH (`requirements.txt` lists where to get it).

```
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python poaching_detection_system.py --input input.mp4
```

The first run downloads YAMNet from TensorFlow Hub. A preview window shows each annotated frame (Esc stops early); `--no-display` runs without it, and `--output-dir` changes where the audio and the alert images go (default `output`).

## Training notebooks

- **`audio-train.ipynb`** (Kaggle). Approach 1 labels each file by its peak loudness and is not used. Approach 2 cuts the audio into 1-second windows every 0.5 seconds (65,823 windows) and trains the classifier the pipeline loads, `models/gunshot_detection_model_sliding.h5`.
- **`human_detect_train.ipynb`** (Colab). Fine-tunes YOLO11n on a one-class people dataset (2,702 training and 373 validation images, 50 epochs). The pipeline does not load these weights yet; it uses the stock COCO YOLO11n in `models/`.

## Results

| Component | Data | Reported | Caveat |
|---|---|---|---|
| Gunshot classifier | 13,165 one-second test windows | accuracy 0.99; gunshot precision 0.97, recall 0.98, F1 0.97 | The windows overlap by half and were split at random, and the test windows also chose the stopping epoch, so windows from the same recording sit on both sides. Read it as an optimistic estimate, not a held-out one. |
| Person detector (fine-tuned) | 373 validation images | precision 0.905, recall 0.840, mAP50 0.916, mAP50-95 0.656 | The same images chose the best epoch, and the pipeline does not use these weights yet. |
| Combined alert | the sample clip | not measured | No labeled video has been evaluated yet. |

## Limitations

- The classifier was trained on standardized embeddings, but the scaler was not saved, so the pipeline feeds it unscaled embeddings. Until the audio notebook is re-run to save the scaler, live predictions can differ from the notebook's numbers.
- The audio numbers above are optimistic (see Results); an honest estimate needs a split by recording.
- The pipeline uses the stock COCO YOLO11n weights, not the fine-tuned ones.
- The script saves one image per flagged frame, so a 20-second clip can produce over a hundred near-identical images.

## Project structure

- `poaching_detection_system.py`: the pipeline (audio extraction, both detectors, the decision rule and the alert images)
- `audio-train.ipynb`: training of the gunshot classifier (Kaggle)
- `human_detect_train.ipynb`: fine-tuning of YOLO11n (Colab)
- `models/`: `gunshot_detection_model_sliding.h5` (the classifier the pipeline loads), `gunshot_detection_model.h5` (Approach 1, not used), `label_encoder.pkl` and `yolo11n.pt` (stock COCO weights)
- `input.mp4` and `output/`: the sample clip and its flagged frames
- `requirements.txt`

## Next steps

- Save the embedding scaler with the classifier, and re-run the audio notebook with a split by recording.
- Load the fine-tuned person detector and report its numbers on a held-out set.
- Evaluate the combined alert on labeled video, and save one image per event instead of one per frame.

## Data and model credits

- **Gunshot audio:** [Gunshot Detection Dataset (Custom)](https://www.kaggle.com/datasets/shagnikguha/gunshot-detection-dataset-custom) by shagnikguha on Kaggle (license not stated). Its file names follow the naming scheme of UrbanSound8K (J. Salamon, C. Jacoby and J. P. Bello, "A Dataset and Taxonomy for Urban Sound Research", ACM Multimedia 2014), whose clips are licensed CC BY-NC 3.0.
- **People images:** [People Detection](https://universe.roboflow.com/arizona-state-university-kgkyn/people-detection-jhhbd), version 1, by Arizona State University on Roboflow Universe (CC BY 4.0).
- **[YAMNet](https://www.kaggle.com/models/google/yamnet)** by Google (Apache 2.0), loaded through TensorFlow Hub.
- **[YOLO11](https://docs.ultralytics.com/models/yolo11/)** by Ultralytics (AGPL-3.0).

No training dataset is redistributed in this repository.
