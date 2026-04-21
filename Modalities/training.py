import torch
import torch.nn as nn
import sys
import os

    
class Audio_Training():
    def __init__(self,model):
        self.device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01, momentum=0.9)#use sgd
        
        self.criterion = nn.BCELoss()
        self.guess = []
        self.fine_truth =[]

    def get_labels(self,filepaths):
        pass

    def train_model(self,audio_list,num_epoch):
        gl_labels = self.get_labels()
        for epoch in range(num_epoch):
            total_loss = 0
            for audio, label in zip(audio_list,gl_labels):           
                logits = self.model(audio)
                loss = self.criterion(logits, label) #might need to look into possible errors
                loss.backward()
                total_loss += loss.detach().item()
                self.optimizer.step()
                self.optimizer.zero_grad()
                prediction = torch.argmax(logits, axis=-1).item()
            print(F"EPOCH: {epoch} with Loss: {total_loss}")




