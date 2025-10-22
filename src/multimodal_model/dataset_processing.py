import glob
import pandas as pd
from src.multimodal_model.text_embeddings import Text_Embedding
from src.multimodal_model.audio_embedding import Audio_Embedding


class Dataset_Setup():
    def __init__(self):
        self.list_of_dataset = []
        self.labeled_transcripts = glob.glob("new_labeled_data/*.xlsx")
        self.labeled_audio = glob.glob("processed_wav/*/*.wav")
        self.TextEmbedding = Text_Embedding()
        self.AudioEmbedding = Audio_Embedding()


    def audio_number(self,filepath):
        split = filepath.split("/",2)
        return int(split[1])

    
    def transcript_number(self,filepath):
        split = filepath.split("new_labeled_data/combined_",1)
        number = split[1].split("_",1)
        return int(number[0])    

    def get_rownumber(self,filepath):
        split = filepath.split("ROW",1)
        temp = split[1].split("_",1)
        return int(temp[0])
    
    def get_speaker(self,row_number, dataframe):
        for index, row in dataframe.iterrows():
            if index == row_number:
                return int(row['Speaker Based On Transcript Labels'])
            
    def audio_file_mapping(self):
        #creating a mapping between the audio filepath and corresponding transcript title
        for index in range(len(self.labeled_audio)):
            audio_filepath = self.labeled_audio[index]
            processing_number = self.audio_number(audio_filepath)
            transcript_title = ""
            for item in self.labeled_transcripts:
                if self.transcript_number(item) == processing_number:
                    transcript_title = item
            self.list_of_dataset.append({audio_filepath:transcript_title})

    def text_audio_embedding_check(self,te,ae):
        for index in range(len(ae)):
            if ae[index] is None:
                print(f"Removing index: {index}")
                del ae[index]
                del truth[index]
                del te[index]
        print("Filtered through AE")      
        for index in range(len(te)):
            if te[index] is None:
                print(f"Removing index: {index}")
                del ae[index]
                del truth[index]
                del te[index]  
        print("Filtered through TE")
        print(te[0].shape)
        try:
            print(ae[0].shape)
        except:
            temp_ae = ae[1:]
            temp_te = te[1:]
            truth = truth[1:]
        for index in range(len(ae)):
            if ae[index] is None:
                print(f"Removing index: {index}")
                del ae[index]
                del truth[index]
                del te[index]
        print("Filtered through AE")      
        for index in range(len(te)):
            if te[index] is None:
                print(f"Removing index: {index}")
                del ae[index]
                del truth[index]
                del te[index]            
        print("Filtered through TE")
        print(te[0].shape)
        try:
            print(ae[0].shape)
        except:
            temp_ae = ae[1:]
            temp_te = te[1:]
            truth = truth[1:]  
    def create_text_audio_embedding_creation(self):
        te = []
        ae = []
        truth = []
        count = 0
        #for index in range(100):
        for index in range(int(len(self.list_of_dataset))):
            print(count)
            count+=1
            audio_filepath = list(self.list_of_dataset[index].keys())[0]#str(list_of_dataset[index].keys())  
            dictionary_value = list(self.list_of_dataset[index].values())[0]#str(list_of_dataset[index].values())
            row_number = self.get_rownumber(audio_filepath)
            df = pd.read_excel(dictionary_value)
            text_embeddings = self.TextEmbedding.text_embedding(row_number,df)
            audio_embeddings = self.AudioEmbedding.audio_embedding(audio_filepath)
            if audio_embeddings is not None and text_embeddings is not None:
                te.append(text_embeddings)
                ae.append(audio_embeddings)
                speaker_temp_label= self.get_speaker(row_number,df)
                truth.append(speaker_temp_label)
                print("Successfully added:")
                print(f"Audio file path: {audio_filepath}, Text File: {dictionary_value} and Label: {speaker_temp_label}")
            print("Complete embedding: ", str(index))
        print("Finished with embeddings")
        return te, ae, truth
