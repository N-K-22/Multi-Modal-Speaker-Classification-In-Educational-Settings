import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel ,AutoModelForSequenceClassification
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

class TransformerEncoder(nn.Module):
    def __init__(self, batch_size,number_features, audio_encoder,audio_tokenizer,text_encoder,text_tokenizer, audio_dim,text_dim,fusion_dim,num_classes=2,hidden_dim=None):
        super(TransformerEncoder,self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(number_features,audio_dim,kernel_size=3,stride=1),
            nn.BatchNorm1d(audio_dim),
            nn.ReLU(),
            nn.MaxPool1d(3),
            nn.Flatten(),
            nn.Linear(audio_dim*((audio_dim-5)//3+1),hidden_dim) #recalculate the math
        )
        self.audio_encoder =  nn.Sequential(
            nn.Linear(hidden_dim,audio_dim),
            nn.ReLU()
        )

        self.text_tokenizer = AutoTokenizer.from_pretrained(text_tokenizer)
        self.text_encoder = AutoModel.from_pretrained(pretrained_model_name_or_path=text_encoder,config=f"{text_encoder}/config.json")

        self.fusion_classifier = nn.Sequential(
            nn.Linear(audio_dim+text_dim,fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(fusion_dim,num_classes)
        )

    def forward(self,audio,text):
        #extract feature vectors for each modality
        audio_tokens = self.conv1(audio)
        text_tokens = self.text_tokenizer(text,return_tensors='pt',padding=True,truncation=True).to(audio.device)
        audio_encoding = self.audio_encoder(audio_tokens)
        text_encoding = self.text_encoder(**text_tokens).last_hidden_state
        text_encoding = text_encoding[:,0,:]
        intermediate_fusion_output = torch.cat((text_encoding,audio_encoding),dim=1)
        #classification layer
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
    


