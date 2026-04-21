import torch
import torch.nn as nn
import sys
import os
import glob
from audio_cnn import AudioCNN
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, precision_recall_fscore_support



class Audio_Training():
    def __init__(self,num_classes):
        self.device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = AudioCNN(num_classes=num_classes)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01, momentum=0.9)#use sgd
        self.criterion = nn.CrossEntropyLoss()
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
        gl_labels = self.get_labels(audio_list)
        #print(audio_list)
        for epoch in range(num_epoch):
            total_loss = 0
            count = 0
            for audio_file, label in zip(audio_list,gl_labels):   
                if count%10 == 0:
                    print(f"Iteration {count} of {len(audio_list)}")
                count+=1
                audio = self.model.create_spectrogram(str(audio_file))
                if audio == None:
                    continue
                else:
                    audio_tensor = audio.to(next(self.model.parameters()).device)
                    label_tensor = torch.tensor([label],dtype=torch.long).to(audio_tensor.device)
                    logits = self.model(audio_tensor)
                    #print(f"logits shape: {logits.shape}")        # should be (1, 2)
                    #print(f"label_tensor shape: {label_tensor.shape}")  # should be (1,)
                    loss = self.criterion(logits, label_tensor) #might need to look into possible errors
                    loss.backward()
                    total_loss += loss.detach().item()
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                
            print(F"Epoch: {epoch} with Loss: {total_loss}")
        torch.save(self.model.state_dict(),"AudioCNN.pt")
        print("Model saved to AudioCNN.pt")
    def evaluate_model(self,audio_list):
        truth = self.get_labels(audio_list)
        gl_truth_labels = []
        sig = nn.Sigmoid()
        pred = []
        for audio_file, gl_label in zip(audio_list,truth):
            with torch.no_grad():
                audio = self.model.create_spectrogram(audio_file)
                if audio == None:
                    continue
                else:
                    output = self.model(**audio)
                    probability = sig(output.logits.squeeze())
                    print(f"Sigmoid Probability: {probability}")
                    predicted_class_id = torch.argmax(output.logits, axis=-1).item()
                    pred.append(predicted_class_id)
                    gl_truth_labels.append(gl_label)
        self.display_matrix(gl_truth_labels,pred)


    def display_matrix(self,true,pred):
        plt.figure(figsize=(4,3))
        print("Visualization Begins")
        cm = confusion_matrix(true, pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Teacher","Student"])
        disp.plot(cmap='Blues',xticks_rotation='horizontal')
        plt.title("Confusion Matrix for Speaker Classification")
        plt.show()
        print(f"Description:")
        print("if predicted is teacher and actual is teacher then actual is teacher then it is a true positive")
        print("if predicted is teacher but actual is student then it is a false negative")
        print("if predicted is student but actual is student then it is a true negative")
        print("if predicted is student but actual is teacher then it is a false positive")
        tn, fp, fn, tp = confusion_matrix(true,pred).ravel()
        print(f"\nTrue Negatives (TN): {tn}")
        print(f"False Positives (FP): {fp}")
        print(f"False Negatives (FN): {fn}")
        print(f"True Positives (TP): {tp}")
        print(classification_report(true,pred))

if __name__ == "__main__":
    num_epochs = 15
    list_audio_files = glob.glob("processed_wav/*/*.wav")
    print(f"Number of Files: {len(list_audio_files)}")
    trainer =  Audio_Training(2)
    training_list = list_audio_files[:(len(list_audio_files)//2)]
    testing_list = list_audio_files[(len(list_audio_files)//2):]
    print("Starting Training")
    trainer.train_model(training_list,15)
    trainer.evaluate_model(testing_list)
