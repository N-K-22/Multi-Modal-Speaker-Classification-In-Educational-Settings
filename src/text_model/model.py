import os
import sys
import pandas as pd
import torch
import glob

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.text_model.finetuning import TextModelFinetuned
from src.metrics.performance import blue_colored_display_performance,  statistics

class TextModel():
    def __init__(self):
        self.model_components = TextModelFinetuned()
        self.model_components.model_setup()
        self.tokenizer = self.model_components.text_model_components.tokenizer
        self.trainer = self.model_components.trainer
        self.filenames = glob.glob("labeled_data/*.xlsx")
        self.id2label = self.model_components.id2label
        self.label2id = self.model_components.label2id
    def run_model(self):
        print("Running Model")
        truth = []
        guess =  []
        count = 0
        for i in range(len(self.filenames)):
            df = pd.read_excel(self.filenames[i],skiprows=0,usecols=['Transcript','Speaker Based On Transcript Labels'])
            list_of_transcripts = df.values.tolist()
            for index,row in df.iterrows():
                transcript = row['Transcript']
                true_label = row['Speaker Based On Transcript Labels'] 
                tokens = self.tokenizer(transcript, return_tensors='pt',truncation=True)
                tokens = {k: v.to(self.trainer.model.device) for k,v in tokens.items()}
                with torch.no_grad(): #going to map out the outputs of the model to see how to handle things --> was recommended to use sigmoid for binary classification
                    output = self.trainer.model(**tokens) 
                    print(f"Output for {self.filenames[i]} with row {row}: \n {output}")
                    #print(f"Size: {output.logits.shape}")
                    print(f"Logits: {output.logits}") 
                    sig = torch.nn.Sigmoid()
                    probability = sig(output.logits.squeeze())
                    print(f"Sigmoid Probability: {probability}")


                    predicted_class_id = torch.argmax(output.logits, axis=-1).item() # Get predicted class id
                    predicted_label = self.id2label[predicted_class_id] # Get predicted label
                    print(f"True Label: {true_label}, Predicted Label: {predicted_label}") # Print true and predicted labels
                    truth.append(true_label)
                    guess.append(predicted_label)
                    count+=1
                    print(f"Count: {count}")
        print("Starting Metric Evaluation")
        numerical_guess = []
        for i in range(len(guess)):
            if guess[i] == 'TEACHER':
                numerical_guess.append(0)
            if guess[i] == 'STUDENT':
                numerical_guess.append(1)
        blue_colored_display_performance(truth,numerical_guess)
        print(statistics(truth,numerical_guess))


if __name__ == "__main__":
    model = TextModel()
    model.run_model()
