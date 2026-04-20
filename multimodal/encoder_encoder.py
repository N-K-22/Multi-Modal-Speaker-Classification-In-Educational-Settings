import torch
import torch.nn as nn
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

class TransformerMultiModal(nn.Module):
    def __init__(self, audio_encoder,audio_tokenizer,text_encoder,text_tokenizer, audio_dim,text_dim,fusion_dim,num_classes=2,hidden_dim=None):
        super(TransformerMultiModal,self).__init__()

        self.audio_encoder = nn.Sequential(
            nn.Linear(audio_dim,audio_dim), #should I use hidden dimension instead of audio_dimensions? 
            nn.ReLU()
        )

        self.text_encoder = nn.Sequential(
            nn.Linear(text_dim,text_dim),
            nn.ReLU()
        )

        self.fusion_classifier = nn.Sequential(
            nn.Linear(audio_dim+text_dim,fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(fusion_dim,num_classes)
        )

    def forward(self,audio,text):
        audio_encoding = self.audio_encoder(audio)
        text_encoding = self.text_encoder(text)
        intermediate_fusion_output = torch.cat((text_encoding,audio_encoding),dim=1)
        logits = self.fusion_classifier(intermediate_fusion_output)
        return logits
    

def train(model):
    model.train()


def evaluate(model):
    model.evaluate()
    

if __name__ == "__main__":
    #train on first half of the filename paths
    #evaluate on the second half of the filename path
    pass
    


