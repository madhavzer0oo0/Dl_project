# Dysarthria Detection and Severity Grading

This project implements a multi-task deep learning system to detect dysarthric speech (binary classification) and predict its severity (continuous regression on a 0-3 scale) using the TORGO dataset.

## Features
- **Speaker-wise Stratified Split**: Ensures rigorous evaluation by completely holding out test speakers to avoid data leakage.
- **Dynamic Augmentation**: On-the-fly waveform augmentations (Gaussian noise, Pitch Shift) for robustness.
- **Multi-Task Learning**: Shared encoder with dedicated heads for Detection (BCE) and Severity (MSE).
- **Class Imbalance Handling**: Automatically computes and uses class weights in the loss function.
- **Dual Architectures**:
  - `wav2vec2`: Primary model fine-tuning `facebook/wav2vec2-base` on raw audio waveforms.
  - `cnn`: Baseline model using a 2D CNN over pre-computed Mel Spectrograms.

## Setup

1. **Install Requirements:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare Dataset:**
   Place your TORGO subset in the `dataset/` folder. It must contain:
   - `dataset/audio/`: Directory with all `.wav` files.
   - `dataset/labels.csv`: A CSV file with columns: `path`, `label`, `severity`, `speaker_id`.

3. **Preprocess Data:**
   Run the preprocessing script to resample audio to 16kHz, segment into 4-second chunks, extract Mel Spectrograms for the baseline, and split the data speaker-wise:
   ```bash
   python data_preprocessing.py
   ```
   *Outputs will be saved in `dataset_processed/`.*

## Training

Train the primary Wav2Vec 2.0 multi-task model:
```bash
python train.py --model_type wav2vec2 --batch_size 16 --epochs 50
```

Train the CNN baseline:
```bash
python train.py --model_type cnn --batch_size 32 --epochs 50
```

The best model checkpoint based on validation loss will be saved in the `checkpoints/` directory.

## Evaluation

Evaluate a trained model on the unseen Test set:
```bash
python evaluate.py --model_type wav2vec2 --checkpoint_path checkpoints/best_wav2vec2.pt
```
This will print out:
- Classification: Accuracy, Precision, Recall, F1-Score.
- Severity Regression: MAE, Quadratic Weighted Kappa (QWK).
- A confusion matrix plot will be saved in the `results/` directory.

## Inference

To predict dysarthria and its severity on a single, new `.wav` file:
```bash
python inference.py --audio_path test.wav --model_type wav2vec2 --checkpoint_path checkpoints/best_wav2vec2.pt
```

## Structure
- `data_preprocessing.py`: Handles chunking, resampling, Mel-extraction, and splits.
- `dataset.py`: PyTorch Datasets with dynamic augmentations.
- `model.py`: Multi-task model architectures.
- `train.py`: Training and validation loops with Early Stopping.
- `evaluate.py`: Test set evaluation and metrics.
- `inference.py`: CLI script for single-file prediction.
- `utils.py`: Helpers for metrics and plotting.
