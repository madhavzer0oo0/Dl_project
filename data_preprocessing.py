import os
import pandas as pd
import numpy as np
import torchaudio
import torch
import librosa
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
import json

def process_and_chunk_audio(df, source_dir='dataset', target_dir='dataset_processed', target_sr=16000, chunk_length_sec=4.0):
    """
    Reads the original labels.csv, normalizes audio to 16kHz, clips/chunks into fixed length segments,
    and saves the processed files and a new labels.csv.
    """
    os.makedirs(os.path.join(target_dir, 'audio'), exist_ok=True)
    
    chunk_samples = int(target_sr * chunk_length_sec)
    processed_records = []
    
    for _, row in df.iterrows():
        source_path = os.path.join(source_dir, row['path'])
        
        # Check if file exists
        if not os.path.exists(source_path):
            print(f"Warning: File not found {source_path}")
            continue
            
        try:
            # Load audio
            waveform, sr = torchaudio.load(source_path)
            
            # Convert to mono if necessary
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
                
            # Resample
            if sr != target_sr:
                resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
                waveform = resampler(waveform)
                
            total_samples = waveform.shape[1]
            
            # If audio is very short (less than 1 sec), we might skip or pad. Let's pad.
            if total_samples == 0:
                continue
                
            # Chunking logic
            num_chunks = int(np.ceil(total_samples / chunk_samples))
            
            for i in range(num_chunks):
                start_sample = i * chunk_samples
                end_sample = start_sample + chunk_samples
                
                chunk = waveform[:, start_sample:end_sample]
                
                # Pad if chunk is smaller than required (e.g. last chunk)
                if chunk.shape[1] < chunk_samples:
                    padding = chunk_samples - chunk.shape[1]
                    chunk = torch.nn.functional.pad(chunk, (0, padding))
                
                # Save chunk
                base_name = os.path.basename(row['path']).split('.')[0]
                chunk_filename = f"{base_name}_chunk{i}.wav"
                chunk_rel_path = os.path.join('audio', chunk_filename)
                chunk_abs_path = os.path.join(target_dir, chunk_rel_path)
                
                torchaudio.save(chunk_abs_path, chunk, target_sr)
                
                # Record
                processed_records.append({
                    'path': chunk_rel_path,
                    'label': row['label'],
                    'severity': row['severity'],
                    'speaker_id': row['speaker_id']
                })
                
        except Exception as e:
            print(f"Error processing {source_path}: {e}")
            
    processed_df = pd.DataFrame(processed_records)
    processed_df.to_csv(os.path.join(target_dir, 'labels_processed.csv'), index=False)
    return processed_df

def extract_mel_spectrograms(df, processed_dir='dataset_processed', n_mels=128, n_fft=1024, hop_length=512):
    """
    Extracts Mel spectrograms for the CNN baseline.
    Saves them as numpy arrays to speed up training.
    """
    mel_dir = os.path.join(processed_dir, 'mels')
    os.makedirs(mel_dir, exist_ok=True)
    
    for idx, row in df.iterrows():
        audio_path = os.path.join(processed_dir, row['path'])
        mel_filename = os.path.basename(row['path']).replace('.wav', '.npy')
        mel_path = os.path.join(mel_dir, mel_filename)
        
        # We can extract mel specs here using torchaudio or librosa
        # We will use torchaudio for consistency
        waveform, sr = torchaudio.load(audio_path)
        
        mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels
        )
        
        mel_spec = mel_transform(waveform)
        # Convert to log scale (dB)
        mel_spec_db = torchaudio.transforms.AmplitudeToDB()(mel_spec)
        
        # Save as numpy array
        np.save(mel_path, mel_spec_db.squeeze(0).numpy())
        
def perform_data_split(df, target_dir='dataset_processed'):
    """
    Splits the data into Train/Val/Test by speaker_id.
    Ensures no overlap of speakers across splits.
    """
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    train_idx, temp_idx = next(gss1.split(df, groups=df['speaker_id']))
    
    train_df = df.iloc[train_idx]
    temp_df = df.iloc[temp_idx]
    
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    val_idx, test_idx = next(gss2.split(temp_df, groups=temp_df['speaker_id']))
    
    val_df = temp_df.iloc[val_idx]
    test_df = temp_df.iloc[test_idx]
    
    train_df.to_csv(os.path.join(target_dir, 'train.csv'), index=False)
    val_df.to_csv(os.path.join(target_dir, 'val.csv'), index=False)
    test_df.to_csv(os.path.join(target_dir, 'test.csv'), index=False)
    
    print(f"Train set: {len(train_df)} samples, Speakers: {train_df['speaker_id'].nunique()}")
    print(f"Val set: {len(val_df)} samples, Speakers: {val_df['speaker_id'].nunique()}")
    print(f"Test set: {len(test_df)} samples, Speakers: {test_df['speaker_id'].nunique()}")
    
    return train_df

def compute_and_save_class_weights(train_df, target_dir='dataset_processed'):
    """
    Computes class weights to handle imbalance in the training set and saves them.
    """
    labels = train_df['label'].values
    classes = np.unique(labels)
    weights = compute_class_weight('balanced', classes=classes, y=labels)
    
    weights_dict = {int(c): float(w) for c, w in zip(classes, weights)}
    
    with open(os.path.join(target_dir, 'class_weights.json'), 'w') as f:
        json.dump(weights_dict, f)
        
    print(f"Computed Class Weights: {weights_dict}")

if __name__ == "__main__":
    # Example usage (assumes 'dataset/labels.csv' exists)
    source_dir = 'dataset'
    target_dir = 'dataset_processed'
    
    # We will create a dummy dataset structure for demonstration if it doesn't exist.
    if not os.path.exists(os.path.join(source_dir, 'labels.csv')):
        print("Original dataset not found. Please place data in 'dataset/' directory.")
        print("Expected: dataset/labels.csv with columns ['path', 'label', 'severity', 'speaker_id']")
    else:
        print("1. Processing and chunking audio...")
        df = pd.read_csv(os.path.join(source_dir, 'labels.csv'))
        processed_df = process_and_chunk_audio(df, source_dir, target_dir)
        
        print("2. Extracting Mel Spectrograms for CNN Baseline...")
        extract_mel_spectrograms(processed_df, target_dir)
        
        print("3. Performing Speaker-wise Split...")
        train_df = perform_data_split(processed_df, target_dir)
        
        print("4. Computing Class Weights...")
        compute_and_save_class_weights(train_df, target_dir)
        
        print("Data Preprocessing Complete!")
