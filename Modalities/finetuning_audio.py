#if I want more data in the dataset --> look into wav files instead of mp3 files
import transformers
print(transformers.__version__)
from transformers import AutoTokenizer, Wav2Vec2FeatureExtractor
import datasets
import pandas as pd
from datasets import Dataset, concatenate_datasets
import glob
from sklearn.model_selection import train_test_split
import numpy as np
import evaluate
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, precision_recall_fscore_support
import matplotlib.pyplot as plt
import os
from datasets import Audio
from transformers import Wav2Vec2ForSequenceClassification, TrainingArguments, Trainer, AutoModelForAudioClassification
import soundfile as sf
import librosa
import torch
import os
import random
import logging
import sys
import subprocess

print("Finished Importing Everything")
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="librosa")
warnings.filterwarnings("ignore", category=UserWarning, module="librosa")
log_filename = "training_log_audio_SLURM.txt"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename, mode='w'),
        logging.StreamHandler(sys.stdout)
    ]
)
 
class PrintToLogger:
    """Redirect print statements to both console and log file."""
    def __init__(self, original_stdout):
        self.original_stdout = original_stdout
 
    def write(self, message):
        if message.strip():
            logging.info(message.strip())
        else:
            self.original_stdout.write(message)
 
    def flush(self):
        self.original_stdout.flush()
 
    def isatty(self):
        return self.original_stdout.isatty()
 
sys.stdout = PrintToLogger(sys.stdout)


#remove lines above
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
os.environ["PYTHONHASHSEED"] = str(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.cuda.manual_seed_all(seed)


def get_freer_gpu():
    #execute nvidia-smi command and parse output
    os.system('nvidia-smi -q -d Memory |grep -A4 GPU|grep Free > tmp')
    memory_available = [int(x.split()[2]) for x in open('tmp', 'r').readlines()]
    os.remove('tmp')  
    if not memory_available:
        return None 
    return memory_available.index(max(memory_available))

def preprocess_logits_for_metrics(logits, labels):
    pred_ids = torch.argmax(logits, dim=-1)
    return pred_ids, labels

def get_speaker(filepath):
    temp = filepath.split("SPEAKER",1)
    #print(temp[1][0])
    return temp[1][0]

def prepare_dataset(filepath):
    try:
        audio_data, sample_rate = librosa.load(filepath)
        #audio_data, sample_rate = librosa.load(filepath, sr=None, res_type='soxr_hq')
        #audio_segment = AudioSegment.from_mp3(filepath)
        #sample_rate = audio_segment.frame_rate
        #audio_data = np.array(audio_segment.get_array_of_samples(), dtype=np.float32)
        #audio_data /= np.iinfo(audio_segment.array_type).max  # normalize to [-1, 1]

        #if audio_segment.channels == 2:
         #   audio_data = audio_data.reshape(-1, 2).mean(axis=1)  # stereo -> mono
        if len(audio_data) == 0:
            print(f"[SKIP] Empty audio array: {filepath}")
            return None

        if sample_rate != 22050:
            print(f"Sample rates did not notch: Original SR: {sample_rate}")
            try:
                audio_array = librosa.resample(audio_data,orig_sr=sample_rate, target_sr=22050)
            except Exception as e:
                print(f"[ERROR] {e}")
        else:
            audio_array = audio_data
        return {"audio":audio_array, "fs":sample_rate,"speaker":get_speaker(filepath)}
    except Exception as e:
        print(e)
        return None

def compute_metrics(eval_pred):
    #look into including loss and printing eval_pred
    pred, true_labels, loss = eval_pred
    print(f"Loss: {np.mean(loss):.4}")
    predictions = pred[0]
    print("Classification Report: ")
    print(classification_report(true_labels,predictions)) 
    display_matrix(true_labels,predictions) #recomment if needed
    precision, recall, fscore , discard = precision_recall_fscore_support(y_true=true_labels,y_pred=predictions,average='weighted',zero_division=1)  ###change the average parameter to micro but highly unlikely since weighted can accint for any possible imbalances
    stats = {"precision": precision, "recall": recall, "f score": fscore}
    print(f"Accumulated Stats Summary for Audio: \n {stats}")
    return stats

def display_matrix(true,pred):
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
    # Print the results
    print(f"\nTrue Negatives (TN): {tn}")
    print(f"False Positives (FP): {fp}")
    print(f"False Negatives (FN): {fn}")
    print(f"True Positives (TP): {tp}")
    print(classification_report(true,pred))

def get_extractor_model(model_name,audio_feature_extractor):
    if model_name == 'wav2vec2':
        audio_feature_extractor = Wav2Vec2FeatureExtractor(feature_size=1,sampling_rate=22050,padding_value=0.0,do_normalize=True,return_attention_mask=False)
        audio_model = Wav2Vec2ForSequenceClassification.from_pretrained("facebook/wav2vec2-base",num_labels=2, label2id=label2id, id2label=id2label)
    else:
        audio_feature_extractor = AutoTokenizer.from_pretrained(audio_feature_extractor)
        audio_model = AutoModelForAudioClassification.from_pretrained(model_name,num_labels = 2,label2id=label2id, id2label=id2label,ignore_mismatched_sizes=True)
    return audio_feature_extractor, audio_model

def preprocess_function(examples):
    audio_arrays = examples["audio"]  # List of audio arrays
    inputs = audio_feature_extractor(audio_arrays,sampling_rate=22050,max_length=50000,padding=True,  truncation=True)
    return { "input_values": inputs["input_values"], "labels": [int(lbl) for lbl in examples["speaker"]]}

def speaker_labeling(dataframe):
    label = []
    for speaker in dataframe['labels']:
        label.append(int(speaker))
    return {'labels' : label}

def get_speaker_truth(filepath):
    split = filepath.split("SPEAKER", 1)
    return split[1][0]


def train_evaluate(count,audio_feature_extractor,audio_model,train_split,test_split,learning_scheduler="reduce_lr_on_plateau",do_train=True,do_eval=True,do_predict=True,eval_strategy='epoch',save_strategy='epoch',load_best_model_at_end='accuracy',per_device_eval_batch_size=16,per_device_train_batch_size=16,weight_decay=0.01,num_train_epochs=15,optim='sgd',schedule_args=None):
    if schedule_args == None:
        audio_training_args = TrainingArguments(output_dir=f"audio_model_{count}",save_total_limit=3,include_for_metrics='loss',lr_scheduler_type=learning_scheduler,do_train=do_train,do_eval=do_eval, do_predict=True,eval_strategy=eval_strategy,save_strategy=save_strategy,load_best_model_at_end=load_best_model_at_end,per_device_train_batch_size=per_device_eval_batch_size,per_device_eval_batch_size=per_device_train_batch_size,weight_decay=weight_decay,num_train_epochs=num_train_epochs,optim=optim)
    else:
        audio_training_args = TrainingArguments(output_dir=f"classifier_{count}",save_total_limit=3,include_for_metrics='loss',lr_scheduler_type=learning_scheduler,do_train=do_train,do_eval=do_eval, do_predict=True,eval_strategy=eval_strategy,save_strategy=save_strategy,load_best_model_at_end=load_best_model_at_end,per_device_train_batch_size=per_device_eval_batch_size,per_device_eval_batch_size=per_device_train_batch_size,weight_decay=weight_decay,num_train_epochs=num_train_epochs,optim=optim,lr_scheduler_kwargs=schedule_args)
    audio_trainer = Trainer(model=audio_model,args=audio_training_args,train_dataset = train_split,eval_dataset=test_split,compute_metrics=compute_metrics)
    print(f"Audio Training Arguments: {audio_training_args}")
    print("Start Training")
    audio_trainer.train()
    print("Starting Evaluation")
    audio_trainer.evaluate()
    truth = []
    guess = []
    count = 0
    skipped = 0
    print("Filtering valid audio files")
    audio_files_valid = []
    for filepath in audio_files_list:
        if os.path.exists(filepath):
            size = os.path.getsize(filepath)
            if size > 1000:  # Files should be at least 1KB
                audio_files_valid.append(filepath)
            else:
                print(f"Skipping corrupted file: {filepath} ({size} bytes)")
    print(f"Original files: {len(audio_files_list)}")
    print(f"Valid files: {len(audio_files_valid)}")
    print(f"Filtered out: {len(audio_files_list) - len(audio_files_valid)} files\n")

    for i in range(len(audio_files_valid)//2, len(audio_files_valid)):
        print(f"Count: {i}")
        try:
            audio_path = audio_files_valid[i]
            audio, samplerate = librosa.load(audio_path, sr=None)
            duration = len(audio) / samplerate
            print(f"File: {os.path.basename(audio_path)}, Duration: {duration:.3f}s, Samples: {len(audio)}")
            if duration < 0.3:
                print(f"Skipping: too short ({duration:.3f}s)")
                skipped += 1
                continue   
            min_samples = int(0.5 * samplerate)
            if len(audio) < min_samples:
                padding = min_samples - len(audio)
                audio = np.pad(audio, (0, padding), mode='constant', constant_values=0)
                print(f"Padded from {len(audio)-padding} to {len(audio)} samples")
            tokens = audio_feature_extractor(
                audio, 
                return_tensors='pt',
                sampling_rate=samplerate,
                padding=True
            )
            tokens = {k: v.to(audio_trainer.model.device) for k, v in tokens.items()}
            with torch.no_grad():
                true_label = get_speaker_truth(audio_files_valid[i])
                output = audio_trainer.model(**tokens)
                if output.logits.numel() == 0:
                    print(f"Skipping: empty logits")
                    skipped += 1
                    continue
                print(f"Logits: {output.logits}") 
                sig = torch.nn.Sigmoid()
                probability = sig(output.logits.squeeze())
                print(f"Sigmoid Probability: {probability}")
                predicted_class_id = torch.argmax(output.logits, axis=-1).item()
                predicted_label = id2label[predicted_class_id]
                print(f"True Label: {true_label}, Predicted Label: {predicted_label}")
                truth.append(int(true_label))
                guess.append(predicted_label)
                count += 1
                print(f"Successfully processed: {count}")      
        except Exception as e:
            print(f"Error for {audio_files_valid[i]}: {e}")
            import traceback
            traceback.print_exc()
            skipped += 1

    print(f"Processing Complete")
    print(f"Successfully processed: {count}")
    print(f"Skipped: {skipped}")
    print(f"Total attempted: {count + skipped}")

    print("Starting Metric Evaluation")
    numerical_guess = []
    for i in range(len(guess)):
        if guess[i] == 'TEACHER':
            numerical_guess.append(0)
        elif guess[i] == 'STUDENT':
            numerical_guess.append(1)

    if len(truth) > 0 and len(numerical_guess) > 0:
        display_matrix(truth, numerical_guess)
        print(classification_report(truth, numerical_guess))
    else:
        print("No valid predictions to evaluate!")


if __name__ == '__main__':
    gpu_id = get_freer_gpu()
    if gpu_id is not None: #more robust error checking
        torch.cuda.set_device(gpu_id)
    audio_files_list = glob.glob("processed_wav/*/*.wav") #update to audio_files_list
    #audio_files_list = glob.glob("processed_audio/*/*.mp3")
    dataset_dict = []
    print(f"Number of Files: {len(audio_files_list)}")
    count = 0
    valid = 0
    for i in range(int(len(audio_files_list)/2)):
        value = prepare_dataset(audio_files_list[i])
        if value != None:
            dataset_dict.append(value)
            valid +=1
            if valid%10==0:
                print(f"Valid Files: {valid} out of {int(len(audio_files_list)/2)} ")
        else:
            count += 1
            if count %10 == 0:
                print(f"Corrupt Files: {count} out of {int(len(audio_files_list)/2)}")        
    print(f"Number of components: {len(dataset_dict)}")
    print(count)
    label2id = {"TEACHER":0, "STUDENT": 1}
    id2label = {0:"TEACHER", 1:"STUDENT"}
    print(f"Labels : {label2id}")
    print(f"ID: {id2label}")
    print("Checking array sizes before dataset creation...")
    #CLAUDE
    for i, item in enumerate(dataset_dict):
        size = len(item['audio'])
        if size > 2_000_000_000:
            print(f"[OVERFLOW] index {i}, filepath implied, size={size}")
        elif size > 1_000_000:
            print(f"[LARGE] index {i}, size={size}")

    print(f"Max array size: {max(len(item['audio']) for item in dataset_dict)}")
    print(f"Total items: {len(dataset_dict)}")
    #CLAUDE
    list_model = ["wav2vec2",'facebook/hubert-large-ls960-ft']  
    for model_name in list_model:
        audio_feature_extractor, audio_model = get_extractor_model(model_name,audio_feature_extractor)
        temp_dataset = Dataset.from_list(dataset_dict)
        final_dataset = temp_dataset.map(preprocess_function, remove_columns=["audio", "speaker","fs"],batched=True)
        final_dataset = final_dataset.map(speaker_labeling,batched=True)
        print(final_dataset)
        print(set(final_dataset['labels']))
        split = final_dataset.train_test_split(seed=42)
        print("Training and Testing Components of the dataset are up")
        audio_train_split = split['train']
        audio_test_split = split['test']
        print("Checking that label distribution is proper across the training and testing dataset split")
        print(f"Training dataset: Teacher(0): {audio_train_split['labels'].count(0)}")
        print(f"Training dataset: Student(s)(1): {audio_train_split['labels'].count(1)}")
        print(f"Testing dataset: Teacher(0): {audio_test_split['labels'].count(0)}")
        print(f"Testing dataset: Student(s)(1): {audio_test_split['labels'].count(1)}")
        print(f"Total labels: {audio_train_split['labels'].count(0) + audio_train_split['labels'].count(1)+ audio_test_split['labels'].count(0) + audio_test_split['labels'].count(1) }")
        list_of_metric_for_best_model = ['loss']
        list_of_eval_strategy = ['epoch',]
        list_of_save_strategy = ['epoch']
        list_of_load_best_model_at_end = ['accuracy']
        list_of_weight_decay =[0.01,0.5,1e-5]
        list_of_num_epochs = [15,25]
        list_of_optim = ['sgd']
        list_of_learning_scheduler = ['reduce_lr_on_plateau']

        count = 0
        
        for metric_for_best_model in list_of_metric_for_best_model:
            for eval_strategy in list_of_eval_strategy:
                for save_strategy in list_of_save_strategy:
                    for load_best_model_at_end in list_of_load_best_model_at_end:
                        for weight_decay in list_of_weight_decay:
                            for num_train_epochs in list_of_num_epochs:
                                for optim in list_of_optim:
                                    for learning_scheduler in list_of_learning_scheduler:
                                        print(f"Model Parameter Tuning Iteration: {count}")
                                        train_evaluate(
                                            count=count,
                                            audio_feature_extractor=audio_feature_extractor,
                                            audio_model=audio_model,
                                            train_split=audio_train_split,
                                            test_split=audio_test_split,
                                            learning_scheduler=learning_scheduler,
                                            eval_strategy=eval_strategy,
                                            save_strategy=save_strategy,
                                            load_best_model_at_end=load_best_model_at_end,
                                            per_device_eval_batch_size=4,
                                            per_device_train_batch_size=4,
                                            num_train_epochs=num_train_epochs,
                                            optim=optim,
                                        )
                                        count += 1
                                        


        

