from datasets import Dataset , concatenate_datasets
import glob
import pandas as pd
from transformers import AutoTokenizer, Trainer, TrainingArguments


class Text_Dataset():
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-cased")
        self.filenames = glob.glob("processed_data/*.xlsx")
        self.temp_finetuning_dataset = []
    def create_tokens(self,dataframe): #create tokenizer set up
        return self.tokenizer(dataframe['Transcript'], padding = 'max_length',truncation=True)

    def speaker_labeling(self,dataframe):
        return {'labels' : [label for label in dataframe['Speaker Based On Transcript Labels']]}


    def dataset_splitting(self):   
        print("Loading in components.....")
        for i in range(len(self.filenames)):
            df = pd.read_excel(self.filenames[i])
            self.temp_finetuning_dataset.append(Dataset.from_pandas(df)) #converting into a Hugging Face dataset

        print("Combining dataframes together to create a dataset....")
        finetuning_dataset = concatenate_datasets(self.temp_finetuning_dataset) #combine together
        finetuning_dataset = finetuning_dataset.map(self.create_tokens,batched=True)
        final_dataset = finetuning_dataset.map(self.speaker_labeling, batched=True)
        split = final_dataset.train_test_split(seed=42)   #set to default training and test sizes of 0.2 and 0.8 respectively
        print("Dataset is split into training and testing partitions.....")

        print("Training and Testing Components of the dataset are set up. Time to verify the counts....")
        print("Defined 2 variables to hold the training and testing splits in the datasets")
        self.train_split = split['train']
        self.test_split = split['test']
        print("Setting up labels.....")
        id2label = {0: "TEACHER", 1: "STUDENT"}
        label2id = {"TEACHER": 0, "STUDENT": 1}
        print(id2label)
        print(label2id)
        print("Checking that label distribution is proper across the training and testing dataset split")
        print(f"Training dataset: Teacher(0): {self.train_split['labels'].count(0)}")
        print(f"Training dataset: Student(s)(1): {self.train_split['labels'].count(1)}")
        print(f"Testing dataset: Teacher(0): {self.test_split['labels'].count(0)}")
        print(f"Testing dataset: Student(s)(1): {self.test_split['labels'].count(1)}")
        print(f"Total labels: {self.train_split['labels'].count(0) + self.train_split['labels'].count(1)+ self.test_split['labels'].count(0) +self.test_split['labels'].count(1) }")
        return self.train_split, self.test_split


if __name__ == "__main__":
    text_dataset = Text_Dataset()
    train_split, test_split = Text_Dataset.dataset_splitting()