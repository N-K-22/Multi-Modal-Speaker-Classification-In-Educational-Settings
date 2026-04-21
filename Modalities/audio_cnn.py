import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import random
import torchaudio
import glob

seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
os.environ["PYTHONHASHSEED"] = str(seed) 
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.cuda.manual_seed_all(seed)


class AudioCNN(nn.Module):
    def __init__(self, num_classes,input_channels=None,out_channels=None,hidden_dim=128):
        super(AudioCNN,self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=2,out_channels=16,kernel_size=3,padding=1,stride=2),
            nn.ReLU(),
            nn.Conv2d(16,32,kernel_size=3,stride=2,padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4,4)),
            nn.Flatten()
        )
        
        self.fc_norm = nn.Sequential(
            nn.Linear(512,hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim,num_classes),
        )
        self.classifier = nn.Sigmoid()

    def forward(self,audio):
        logits = self.conv(audio)
        return self.fc_norm(logits)
    def create_spectrogram(self,audio_file,sr=22050):
        try:
            audio_array, sr = torchaudio.load(str(audio_file))
            mel_spectrogram = torchaudio.transforms.MelSpectrogram(sample_rate=sr,n_fft=1024,win_length=None,hop_length=512,n_mels=64)
            audio_tensor = mel_spectrogram(audio_array).unsqueeze(0)
            return audio_tensor
        except Exception as e:
            print(e)
            return None



# Loss Function: Use nn.CrossEntropyLoss() for classification or nn.MSELoss() for regression.
# Optimizer: Use torch.optim.Adam or SGD to update weights.
# Training Loop: Iterate through your dataset, perform a forward pass, calculate loss, run loss.backward() to compute gradients, and use optimizer.step() to update the model.
