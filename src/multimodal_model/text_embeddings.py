import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class Text_Embedding():
    def __init__(self):
        self.text_model = AutoModelForSequenceClassification.from_pretrained("./text_finetuned_model")
        self.text_tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-cased")



    def text_embedding(self,row_number,dataframe):
        transcribed_transcript = ""
        for index, row in dataframe.iterrows():
            if index == row_number:
                transcribed_transcript = row['Transcript']
                print(f"New Transcribed Transcript for {row_number}: {transcribed_transcript}")
                break

        inputs = self.text_tokenizer(transcribed_transcript, return_tensors='pt',truncation=True,padding=True, max_length=512)
        with torch.no_grad():
            outputs = self.text_model(**inputs, output_hidden_states=True)
            embeddings = outputs.hidden_states[-1].mean(dim=1)
            return embeddings
        
    def text_embedding(self,transcript):
        inputs = self.text_tokenizer(transcript, return_tensors='pt',truncation=True,padding=True, max_length=512)
        with torch.no_grad():
            outputs = self.text_model(**inputs, output_hidden_states=True)
            embeddings = outputs.hidden_states[-1].mean(dim=1)
            return embeddings