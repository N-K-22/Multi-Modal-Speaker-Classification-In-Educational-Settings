import torch
import torch.nn as nn
import sys
import os

from audio_cnn import AudioCNN

class Audio_Training():
    def __init__(self,num_classes):
        self.device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = AudioCNN(num_classes=num_classes)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01, momentum=0.9)#use sgd
        self.criterion = nn.BCELoss()
        self.guess = []
        self.fine_truth =[]

    def get_labels(self,filepaths):
        label = []
        for file in filepaths:
            temp = file.split("_SPEAKER",2)
            label_name = int(temp[1][0])
            label.append(label_name)
        return label

    def train_model(self,audio_list,num_epoch):
        gl_labels = self.get_labels()
        for epoch in range(num_epoch):
            total_loss = 0
            for audio_file, label in zip(audio_list,gl_labels):           
                audio = self.model.create_spectrogram(audio_file)
                if audio == None:
                    continue
                else:
                    audio_tensor = audio.to(next(self.model.parameters()).device)
                    label_tensor = torch.tensor([label],dtype=audio_tensor.dtype).to(audio_tensor.device)
                    logits = self.model(audio)
                    loss = self.criterion(logits, label_tensor) #might need to look into possible errors
                    loss.backward()
                    total_loss += loss.detach().item()
                    self.optimizer.step()
                    self.optimizer.zero_grad()
            print(F"EPOCH: {epoch} with Loss: {total_loss}")
        torch.save(self.model.state_dict(),"AudioCNN.pt")
        print("Model saved to AudioCNN.pt")



