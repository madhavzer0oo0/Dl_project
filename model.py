import torch
import torch.nn as nn
from transformers import Wav2Vec2Model

class Wav2Vec2MultiTask(nn.Module):
    """
    Primary Model: Fine-tuned Wav2Vec 2.0 with Multi-task Heads.
    - Head 1: Binary Classification for Dysarthria detection.
    - Head 2: Regression for Severity prediction.
    """
    def __init__(self, model_name="facebook/wav2vec2-base", freeze_feature_extractor=True):
        super(Wav2Vec2MultiTask, self).__init__()
        
        # Shared Encoder
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name)
        
        # Optionally freeze the CNN feature extractor to save memory and speed up training
        if freeze_feature_extractor:
            self.wav2vec2.feature_extractor._freeze_parameters()

        # The hidden size for wav2vec2-base is 768
        hidden_size = self.wav2vec2.config.hidden_size
        
        # Multi-task Heads
        # Head 1: Dysarthria Classification (0 or 1)
        self.classifier_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1) # Output logits for BCEWithLogitsLoss
        )
        
        # Head 2: Severity Regression (Continuous score)
        self.severity_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1) # Output continuous value
        )

    def forward(self, input_values):
        # Extract features
        outputs = self.wav2vec2(input_values)
        
        # Using mean pooling over the sequence length
        hidden_states = outputs.last_hidden_state
        pooled_output = torch.mean(hidden_states, dim=1)
        
        # Pass through heads
        logits_cls = self.classifier_head(pooled_output).squeeze(-1)
        score_sev = self.severity_head(pooled_output).squeeze(-1)
        
        return logits_cls, score_sev

class CNNMultiTaskBaseline(nn.Module):
    """
    Baseline Model: 2D CNN on Mel Spectrograms with Multi-task Heads.
    Input shape: (Batch, Channels=1, Mel_bins, Time_steps)
    """
    def __init__(self):
        super(CNNMultiTaskBaseline, self).__init__()
        
        # Shared CNN Encoder
        self.shared_encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)) # Global Average Pooling to handle variable time steps
        )
        
        # Multi-task Heads
        self.classifier_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )
        
        self.severity_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, input_values):
        # input_values shape expected: (B, 1, n_mels, time)
        features = self.shared_encoder(input_values)
        pooled_output = features.view(features.size(0), -1) # Flatten
        
        logits_cls = self.classifier_head(pooled_output).squeeze(-1)
        score_sev = self.severity_head(pooled_output).squeeze(-1)
        
        return logits_cls, score_sev
