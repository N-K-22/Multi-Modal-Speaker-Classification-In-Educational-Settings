import torch
import torch.nn as nn
import sys
import os
from tqdm import tqdm


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.multimodal_model.dataset_processing import Dataset_Setup
from src.ENUM.model_status import ModelStatus
from src.multimodal_model.audio_embedding import Audio_Embedding
from src.multimodal_model.text_embeddings import Text_Embedding
from src.multimodal_model.model import MultiModalClassifier
# Implement the AIAI dataloader first but only use one example (dataset[0]) just to help yourself work out how to load transcripts in the dataloader and how to use them
# Your pseudo code should be
# ```bash
# # Load my model
# # Load my optimizer (AdamW is good)
# for (image, timestamp, transcript, audio, label) in tqdm(train_loader, total=train_loader):
#         # preprocess the transcript
#         logits = model(....)
#         # basic loss stuff that you always put along with get_loss representing whatever your loss function is
#         loss = get_loss(....)
#         loss.backward()
#         total_loss += loss.item()
#         optimizer.step()
#         optimizer.zero_grad()
#         # Do some kind of printing of the accuracy and average loss
# ```
    
class MultiModal_Training():
    def __init__(self):
        self.device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = MultiModalClassifier(768, 768,2,768).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        self.criterion = nn.CrossEntropyLoss()
        self.guess = []
        self.fine_truth =[]
        self.DATASET = Dataset_Setup()
        self.audio_embedder = Audio_Embedding()
        self.text_embedder = Text_Embedding()

    def set_status(self,status):
        if status.strip().lower() == ModelStatus.TRAIN:
            self.model.train()
        if status.strip().lower() == ModelStatus.EVALUATE:
            self.model.evaluate()

    def train_model(self,train_loader):
        total_loss = 0
        for (image,timestamp,transcript, audio,label) in tqdm(train_loader, total=train_loader):
            audio_embedding = self.audio_embedder.audio_embedding(audio_data=audio)
            text_embedding = self.text_embedder.text_embedding(transcript=transcript)
            if audio_embedding != None and text_embedding != None:
                logits = self.model(audio_embedding, text_embedding)
                loss = self.criterion(logits, label) #might need to look into possible errors
                loss.backward()
                total_loss += loss.item()
                self.optimizer.step()
                self.optimizer.zero_grad()
                prediction = torch.argmax(logits, axis=-1).item()
                print(f"Prediction: {prediction}, Truth:{label}")
                


