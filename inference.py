import argparse
import torch
import torchaudio
from transformers import Wav2Vec2Processor
from model import Wav2Vec2MultiTask, CNNMultiTaskBaseline
import os
import numpy as np

def predict(audio_path, model, processor, device, model_type='wav2vec2'):
    model.eval()
    
    # Load and resample audio
    waveform, sr = torchaudio.load(audio_path)
    if sr != 16000:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)
        waveform = resampler(waveform)
        
    # Convert to mono if necessary
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
        
    with torch.no_grad():
        if model_type == 'wav2vec2':
            # Processor expects 1D array
            waveform_np = waveform.squeeze(0).numpy()
            input_values = processor(waveform_np, sampling_rate=16000, return_tensors="pt").input_values
            input_values = input_values.to(device)
            
            logits_cls, score_sev = model(input_values)
            
        elif model_type == 'cnn':
            # Extract Mel Spectrogram
            mel_transform = torchaudio.transforms.MelSpectrogram(
                sample_rate=16000,
                n_fft=1024,
                hop_length=512,
                n_mels=128
            )
            mel_spec = mel_transform(waveform)
            mel_spec_db = torchaudio.transforms.AmplitudeToDB()(mel_spec)
            
            # Shape expected by CNN: (Batch, Channels, Mels, Time)
            input_values = mel_spec_db.unsqueeze(0).to(device)
            
            logits_cls, score_sev = model(input_values)
            
    # Post-process outputs
    prob = torch.sigmoid(logits_cls).item()
    is_dysarthric = prob >= 0.5
    
    # Severity is a continuous score trained on [0, 3] targets. 
    # We clip it to [0, 3] for display.
    severity = np.clip(score_sev.item(), 0.0, 3.0)
    
    return {
        'is_dysarthric': is_dysarthric,
        'probability': prob,
        'severity_score': severity
    }

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if not os.path.exists(args.audio_path):
        print(f"Error: Audio file not found at {args.audio_path}")
        return
        
    if not os.path.exists(args.checkpoint_path):
        print(f"Error: Checkpoint not found at {args.checkpoint_path}")
        return

    # Initialize model and processor
    if args.model_type == 'wav2vec2':
        processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
        model = Wav2Vec2MultiTask(freeze_feature_extractor=True).to(device)
    else:
        processor = None
        model = CNNMultiTaskBaseline().to(device)
        
    # Load weights
    model.load_state_dict(torch.load(args.checkpoint_path, map_location=device))
    print("Model loaded successfully.\n")
    
    # Predict
    result = predict(args.audio_path, model, processor, device, args.model_type)
    
    print("--- Prediction Results ---")
    print(f"File: {args.audio_path}")
    print(f"Class: {'Dysarthric' if result['is_dysarthric'] else 'Normal'} (Prob: {result['probability']:.4f})")
    print(f"Severity Score: {result['severity_score']:.2f} / 3.0")
    print("--------------------------")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inference for Dysarthria Detection")
    parser.add_argument('--audio_path', type=str, required=True, help='Path to input .wav file')
    parser.add_argument('--model_type', type=str, choices=['wav2vec2', 'cnn'], default='wav2vec2')
    parser.add_argument('--checkpoint_path', type=str, required=True, help='Path to trained model .pt file')
    
    args = parser.parse_args()
    main(args)
