import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel,AutoModelForAudioClassification,AutoModelForSequenceClassification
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
        self.audio_tokenizer =  AutoTokenizer.from_pretrained(audio_tokenizer)
        self.text_tokenizer = AutoTokenizer.from_pretrained(text_tokenizer)
        self.text_encoder = AutoModel.from_pretrained(pretrained_model_name_or_path=text_encoder,config=f"{text_encoder}/config.json")
        self.audio_encoder = AutoModel.from_pretrained(pretrained_model_name_or_path=audio_encoder,config=f"{audio_encoder}/config.json")

        self.fusion_classifier = nn.Sequential(
            nn.Linear(audio_dim+text_dim,fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(fusion_dim,num_classes)
        )

    def forward(self,audio,text,sr):
        #extract feature vectors for each modality
        audio_tokens = self.audio_tokenizer(audio,return_tensors='pt',sampling_rate=sr,padding=True)
        text_tokens = self.text_tokenizer(text,return_tensors='pt',padding=True,truncation=True).to(audio.device)
        audio_encoding = self.audio_encoder(**audio_tokens).last_hidden_state
        audio_encoding = audio_encoding[:,0,:]
        text_encoding = self.text_encoder(**text_tokens).last_hidden_state
        text_encoding = text_encoding[:,0,:]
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



