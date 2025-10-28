from src.multimodal_model.model import MultiModalClassifier
import torch
import torch.nn as nn
from src.multimodal_model.dataset_processing import Dataset_Setup
from enum import Enum

class ModelStatus(Enum):
    TRAIN = "train"
    EVALUATE = "evaluate"
    
class MultiModal_Training():
    def __init__(self):
        self.device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = MultiModalClassifier(768, 768,2,768).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        self.criterion = nn.CrossEntropyLoss()
        self.guess = []
        self.fine_truth =[]
        self.DATASET = Dataset_Setup()

    def set_status(self,status):
        if status.strip().lower() == ModelStatus.TRAIN:
            self.model.train()
        if status.strip().lower() == ModelStatus.EVALUATE:
            self.model.evaluate()
    def train_model(self):


for epoch in range(5):
    total_loss = 0
    for index in range(len(te)):
        audio_emb = te[index].to(device)
        text_emb = ae[index].to(device)
        logits = model(audio_emb, text_emb)
        label = torch.tensor(truth[index], dtype=torch.long).to(device)
        prediction = torch.argmax(logits, axis=-1).item()
        print(f"Prediction: {prediction}, Truth:{truth[index]}")
       # loss = criterion(logits, label.unsqueeze(0))  # Remove unsqueeze from logits
        #loss = criterion(logits, label.unsqueeze(0))  # Remove batch dim from logits
        loss = criterion(logits, label.unsqueeze(0))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        #print(f"Output: {output}")
        if True:
            guess.append(prediction)
            fine_truth.append(truth[index])
    print("EPOCH FINISHED!!!")
print(f"Loss: {total_loss}")
          

    