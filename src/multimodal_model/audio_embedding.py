from transformers import Wav2Vec2FeatureExtractor, AutoModelForSequenceClassification, AutoTokenizer, Wav2Vec2ForSequenceClassification
import librosa
import torch


class Audio_Embedding():
    def __init__(self):
        self.audio_model = Wav2Vec2ForSequenceClassification.from_pretrained("./audio_trained_model")
        self.audio_feature_extractor = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=44100, padding_value=0.0, do_normalize=True,return_attention_mask=False)

    def get_audio(self,filepath):
        try:
            audio_data, sample_rate = librosa.load(filepath)
            if sample_rate != 44100:
                print(f"Sample rates did not notch: Original SR: {sample_rate}")
                try:
                    audio_array = librosa.resample(audio_data,orig_sr=sample_rate, target_sr=44100)
                except Exception as e:
                    print(f"[ERROR] {e}")
                    return None
            else:
                audio_array = audio_data
            return audio_array
        except Exception as e:
            print(e)
            return None
    
    def audio_embedding_filepath(self,filepath):
        audio_data = self.get_audio(filepath)
        try:
            inputs = self.audio_feature_extractor(audio_data, sampling_rate=44100,max_length=50000,padding=True,  truncation=True,return_tensors='pt') # pad to longest in batch
            with torch.no_grad():
                outputs = self.audio_model(**inputs,  output_hidden_states=True)
                embeddings = outputs.hidden_states[-1].mean(dim=1) 
                return embeddings
        except Exception as e:
            print(e)
            return None
        
    def audio_embedding(self,audio_data):
        try:
            inputs = self.audio_feature_extractor(audio_data, sampling_rate=44100,max_length=50000,padding=True,  truncation=True,return_tensors='pt') # pad to longest in batch
            with torch.no_grad():
                outputs = self.audio_model(**inputs,  output_hidden_states=True)
                embeddings = outputs.hidden_states[-1].mean(dim=1) 
                return embeddings
        except Exception as e:
            print(e)
            return None
    