import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
import torchaudio
import torchaudio.functional as F
import random

class AudioAugmenter:
    """Applies on-the-fly augmentations to waveforms."""
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate

    def add_noise(self, waveform, snr_db=10):
        """Adds white noise at a specific Signal-to-Noise Ratio."""
        noise = torch.randn_like(waveform)
        
        power_s = torch.mean(waveform ** 2)
        power_n = torch.mean(noise ** 2)
        
        # Calculate multiplier to achieve target SNR
        k = torch.sqrt(power_s / (power_n * (10 ** (snr_db / 10))))
        
        return waveform + k * noise
        
    def pitch_shift(self, waveform, n_steps):
        """Shifts pitch by n_steps (semitones)."""
        return F.pitch_shift(waveform, self.sample_rate, n_steps)

    def __call__(self, waveform):
        # Randomly apply augmentations
        if random.random() < 0.3:
            snr = random.uniform(5, 20)
            waveform = self.add_noise(waveform, snr_db=snr)
            
        if random.random() < 0.3:
            # Shift between -2 and 2 semitones
            steps = random.randint(-2, 2)
            if steps != 0:
                waveform = self.pitch_shift(waveform, steps)
                
        # Time stretch is computationally heavy for on-the-fly 1D. We skip it or 
        # use SpeedPerturbation which resamples. For stability, we stick to noise & pitch.
        
        return waveform

class TorgoWav2VecDataset(Dataset):
    """Dataset for Wav2Vec2. Loads raw waveforms."""
    def __init__(self, csv_file, root_dir, processor=None, augment=False):
        self.data_frame = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.processor = processor
        self.augment = augment
        self.augmenter = AudioAugmenter(sample_rate=16000)

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        audio_path = os.path.join(self.root_dir, self.data_frame.iloc[idx]['path'])
        label = self.data_frame.iloc[idx]['label']
        severity = self.data_frame.iloc[idx]['severity']

        waveform, sr = torchaudio.load(audio_path)
        
        if self.augment:
            waveform = self.augmenter(waveform)

        # Squeeze channel dimension if mono
        waveform = waveform.squeeze(0).numpy()

        if self.processor is not None:
            # Processor normalizes and converts to model input format
            input_values = self.processor(waveform, sampling_rate=16000, return_tensors="pt").input_values
            input_values = input_values.squeeze(0)  # Remove batch dim added by processor
        else:
            input_values = torch.tensor(waveform)

        return {
            'input_values': input_values,
            'label': torch.tensor(label, dtype=torch.float),
            'severity': torch.tensor(severity, dtype=torch.float)
        }

class TorgoMelDataset(Dataset):
    """Dataset for CNN Baseline. Loads pre-computed Mel spectrograms."""
    def __init__(self, csv_file, root_dir):
        self.data_frame = pd.read_csv(csv_file)
        self.root_dir = root_dir

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        rel_path = self.data_frame.iloc[idx]['path']
        mel_rel_path = rel_path.replace('audio\\', 'mels\\').replace('audio/', 'mels/').replace('.wav', '.npy')
        
        # In case the directory structure was saved slightly differently
        if 'mels' not in mel_rel_path:
            mel_filename = os.path.basename(rel_path).replace('.wav', '.npy')
            mel_path = os.path.join(self.root_dir, 'mels', mel_filename)
        else:
            mel_path = os.path.join(self.root_dir, mel_rel_path)

        mel_spec = np.load(mel_path)
        label = self.data_frame.iloc[idx]['label']
        severity = self.data_frame.iloc[idx]['severity']

        # Add channel dimension for CNN (1, n_mels, time)
        mel_spec = torch.tensor(mel_spec, dtype=torch.float).unsqueeze(0)

        return {
            'input_values': mel_spec,
            'label': torch.tensor(label, dtype=torch.float),
            'severity': torch.tensor(severity, dtype=torch.float)
        }

def wav2vec_collate_fn(batch):
    """
    Collate function for Wav2Vec2 to dynamically pad sequences to the longest in the batch.
    """
    input_values = [item['input_values'] for item in batch]
    labels = torch.stack([item['label'] for item in batch])
    severities = torch.stack([item['severity'] for item in batch])
    
    # Pad input_values
    input_values_padded = torch.nn.utils.rnn.pad_sequence(input_values, batch_first=True, padding_value=0.0)
    
    return {
        'input_values': input_values_padded,
        'label': labels,
        'severity': severities
    }
