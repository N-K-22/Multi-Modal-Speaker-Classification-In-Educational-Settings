import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import random

seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
os.environ["PYTHONHASHSEED"] = str(seed) 
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.cuda.manual_seed_all(seed)


#covnert into MFCCs

class AudioCNN(nn.Module):
    def __init__(self, num_classes,input_channels,out_channels):
        super(AudioCNN,self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=1,out_channels=16,kernel_size=3,padding=1,stride=2),
            nn.ReLU(),
            nn.Conv2d(16,32,kernel_size=3,stride=2,padding=1),
            nn.ReLU(),
            nn.Flatten()
        )
        
        self.fc_norm = nn.Sequential(
            nn.Linear(8192,128),
            nn.ReLU(),
            nn.Linear(128,num_classes),
        )
        self.classifier = nn.Sigmoid()

    def forward(self,audio):
        return self.fc_norm(self.conv(audio))

# Loss Function: Use nn.CrossEntropyLoss() for classification or nn.MSELoss() for regression.
# Optimizer: Use torch.optim.Adam or SGD to update weights.
# Training Loop: Iterate through your dataset, perform a forward pass, calculate loss, run loss.backward() to compute gradients, and use optimizer.step() to update the model.

def train():
    pass
def evaluate():
    pass