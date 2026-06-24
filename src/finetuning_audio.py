from datasets import Dataset
import glob
import numpy as np
from sklearn.metrics import classification_report
from transformers import Wav2Vec2ForSequenceClassification, TrainingArguments, Trainer, AutoModelForAudioClassification,AutoFeatureExtractor, AutoTokenizer, Wav2Vec2FeatureExtractor
import librosa
import torch
from src.metrics import display_matrix, compute_metrics
from src.terminal_tracking import PrintToLogger
import os
import random
import logging
import sys
import warnings
import traceback
import argparse


def get_freer_gpu():
    os.system('nvidia-smi -q -d Memory |grep -A4 GPU|grep Free > tmp')
    memory_available = [int(x.split()[2]) for x in open('tmp', 'r').readlines()]
    if not memory_available:
        return None 
    return memory_available.index(max(memory_available))

def preprocess_logits_for_metrics(logits, labels):
    pred_ids = torch.argmax(logits, dim=-1)
    return pred_ids, labels

def get_speaker(filepath):
    temp = filepath.split("SPEAKER",1)
    return temp[1][0]

def prepare_dataset(filepath):
    try:
        audio_data, sample_rate = librosa.load(filepath)
        if len(audio_data) == 0:
            print(f"[DATASET] [SKIP] Empty audio array: {filepath}")
            return None
        if sample_rate != 16000:
            print(f"[DATASET] Sample rates did not notch: Original SR: {sample_rate}")
            try:
                audio_array = librosa.resample(audio_data,orig_sr=sample_rate, target_sr=16000)
            except Exception as e:
                print(f"[ERROR] {e}")
        else:
            audio_array = audio_data
        return {"audio":audio_array, "fs":sample_rate,"speaker":get_speaker(filepath)}
    except Exception as e:
        print(e)
        return None


def get_extractor_model(model_name):
    if model_name == 'wav2vec2':
        audio_feature_extractor = Wav2Vec2FeatureExtractor(feature_size=1,sampling_rate=16000,padding_value=0.0,do_normalize=True,return_attention_mask=False)
        audio_model = Wav2Vec2ForSequenceClassification.from_pretrained("facebook/wav2vec2-base",num_labels=2, label2id=label2id, id2label=id2label)
    else:
        audio_feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
        audio_model = AutoModelForAudioClassification.from_pretrained(model_name,num_labels = 2,label2id=label2id, id2label=id2label,ignore_mismatched_sizes=True)
    return audio_feature_extractor, audio_model

def preprocess_function(examples):
    audio_arrays = examples["audio"]  
    inputs = audio_feature_extractor(audio_arrays,sampling_rate=16000,max_length=50000,padding=True,  truncation=True)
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
        audio_training_args = TrainingArguments(output_dir=f"wav2vec2_audio_model_{count}",include_for_metrics='loss',lr_scheduler_type=learning_scheduler,do_train=do_train,do_eval=do_eval, do_predict=True,eval_strategy=eval_strategy,save_strategy=save_strategy,load_best_model_at_end=load_best_model_at_end,per_device_train_batch_size=per_device_eval_batch_size,per_device_eval_batch_size=per_device_train_batch_size,weight_decay=weight_decay,num_train_epochs=num_train_epochs,optim=optim)
    else:
        audio_training_args = TrainingArguments(output_dir=f"wav2vec2_audio_classifier_{count}",include_for_metrics='loss',lr_scheduler_type=learning_scheduler,do_train=do_train,do_eval=do_eval, do_predict=True,eval_strategy=eval_strategy,save_strategy=save_strategy,load_best_model_at_end=load_best_model_at_end,per_device_train_batch_size=per_device_eval_batch_size,per_device_eval_batch_size=per_device_train_batch_size,weight_decay=weight_decay,num_train_epochs=num_train_epochs,optim=optim,lr_scheduler_kwargs=schedule_args)
    audio_trainer = Trainer(model=audio_model,args=audio_training_args,train_dataset = train_split,eval_dataset=test_split,compute_metrics=compute_metrics)
    print(f"[TRAINING] Audio Training Arguments: {audio_training_args}")
    print("[TRAINING] Start Training")
    audio_trainer.train()
    print("[VERFICATION] Starting Evaluation")
    audio_trainer.evaluate()
    truth = []
    guess = []
    count = 0
    skipped = 0
    print("[DATASET] Filtering valid audio files")
    audio_files_valid = []
    for filepath in audio_files_list:
        if os.path.exists(filepath):
            size = os.path.getsize(filepath)
            if size > 1000:  
                audio_files_valid.append(filepath)
            else:
                print(f"[DATASET] Skipping corrupted file: {filepath} ({size} bytes)")
    print(f"[DATASET] Original files: {len(audio_files_list)}")
    print(f"[DATASET] Valid files: {len(audio_files_valid)}")
    print(f"[DATASET] Filtered out: {len(audio_files_list) - len(audio_files_valid)} files\n")
    audio_model.eval()
    for i in range(len(audio_files_valid)//2, len(audio_files_valid)):
        try:
            audio_path = audio_files_valid[i]
            audio, samplerate = librosa.load(audio_path, sr=16000)
            duration = len(audio) / samplerate
            print(f"[DATASET] File: {os.path.basename(audio_path)}, Duration: {duration:.3f}s, Samples: {len(audio)}")
            if duration < 0.3:
                print(f"[DATASET] Skipping: too short ({duration:.3f}s)")
                skipped += 1
                continue   
            min_samples = int(0.5 * samplerate)
            if len(audio) < min_samples: #TODO: Test out without padding --> maybe drop those inputs?
                padding = min_samples - len(audio)
                audio = np.pad(audio, (0, padding), mode='constant', constant_values=0)
                print(f"[DATASET] Padded from {len(audio)-padding} to {len(audio)} samples")
            tokens = audio_feature_extractor(audio, return_tensors='pt',sampling_rate=16000,padding=True)
            tokens = {k: v.to(audio_trainer.model.device) for k, v in tokens.items()}
            with torch.no_grad():
                true_label = get_speaker_truth(audio_files_valid[i])
                output = audio_trainer.model(**tokens)
                if output.logits.numel() == 0:
                    print(f"[ERROR] Empty logits")
                    skipped += 1
                    continue
                predicted_class_id = torch.argmax(output.logits, axis=-1).item()
                predicted_label = id2label[predicted_class_id]
                truth.append(int(true_label))
                guess.append(predicted_label)
                count += 1
        except Exception as e:
            print(f"Error for {audio_files_valid[i]}: {e}")
            traceback.print_exc()
            skipped += 1
    print(f"[VERIFICATION] Processing Complete")
    print(f"[VERIFICATION] Successfully processed: {count}")
    print(f"[VERIFICATION] Skipped: {skipped}")
    print(f"[VERIFICATION] Total attempted: {count + skipped}")
    print("[VERIFICATION] Starting Metric Evaluation")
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
        print("[VERIFICATION] No valid predictions to evaluate!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-f","--file",type=str,default="logging.txt",help="Please Include Filename for Logging Outputs Asynchronously")
    parser.add_argument("-c","--model-iteration",type=int,default=0,help="Please Include the Model Iteration as an Integer")
    parser.add_argument("-d","--dataset-directory",type=str,default="",help="Include Directory as a String Otherwise Defaulting to Other Mechanisms for Dataset Creation")
    args = parser.parse_args()
    log_filename = args.file
    model_iteration = args.model_iteration
    filepath = args.dataset_directory

    warnings.filterwarnings("ignore", category=FutureWarning, module="librosa")
    warnings.filterwarnings("ignore", category=UserWarning, module="librosa")

    logging.basicConfig(level=logging.INFO,format='%(asctime)s - %(message)s',handlers=[logging.FileHandler(log_filename, mode='w'),logging.StreamHandler(sys.stdout)])
    sys.stdout = PrintToLogger(sys.stdout)
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)
    gpu_id = get_freer_gpu()
    if gpu_id is not None: 
        torch.cuda.set_device(gpu_id)
    audio_files_list = glob.glob(filepath) 
    dataset_dict = []
    print(f"[DATASET] Number of Files: {len(audio_files_list)}")
    count = 0
    valid = 0
    for i in range(int(len(audio_files_list)/2)):
        value = prepare_dataset(audio_files_list[i])
        if value != None:
            dataset_dict.append(value)
            valid +=1
            if valid%10==0:
                print(f" [DATASET] Valid Files: {valid} out of {int(len(audio_files_list)/2)} ")
        else:
            count += 1
            if count %10 == 0:
                print(f" [DATASET] Corrupt Files: {count} out of {int(len(audio_files_list)/2)}")        
    print(f"[DATASET] Number of components: {len(dataset_dict)}")
    print(count)
    label2id = {"TEACHER":0, "STUDENT": 1}
    id2label = {0:"TEACHER", 1:"STUDENT"}
    print(f"[DATASET] Labels : {label2id}")
    print(f"[DATASET]ID: {id2label}")
    print("[DATASET]Checking array sizes before dataset creation...")
    print(f"[DATASET] Max array size: {max(len(item['audio']) for item in dataset_dict)}")
    print(f"[DATASET] Total items: {len(dataset_dict)}")
    list_model = ['wav2vec2']
    list_of_metric_for_best_model = ['loss']
    list_of_eval_strategy = ['epoch',]
    list_of_save_strategy = ['epoch']
    list_of_load_best_model_at_end = ['accuracy']
    list_of_weight_decay =[1e-3] #removed 1e-5
    list_of_num_epochs = [10,15]
    list_of_optim = ['sgd',"adamw_torch"]
    list_of_learning_scheduler = ['reduce_lr_on_plateau']

    for model_name in list_model:
        print("[MODEL] Model Name: " + model_name)
        audio_feature_extractor, audio_model = get_extractor_model(model_name)
        temp_dataset = Dataset.from_list(dataset_dict)
        final_dataset = temp_dataset.map(preprocess_function, remove_columns=["audio", "speaker","fs"],batched=True)
        final_dataset = final_dataset.map(speaker_labeling,batched=True)
        print(final_dataset)
        print(set(final_dataset['labels']))
        split = final_dataset.train_test_split(seed=42)
        print("[DATASET] Training and Testing Components of the dataset are up")
        audio_train_split = split['train']
        audio_test_split = split['test']
        print("[DATASET] Checking that label distribution is proper across the training and testing dataset split")
        print(f"          Training dataset: Teacher(0): {audio_train_split['labels'].count(0)}")
        print(f"          Training dataset: Student(s)(1): {audio_train_split['labels'].count(1)}")
        print(f"          Testing dataset: Teacher(0): {audio_test_split['labels'].count(0)}")
        print(f"          Testing dataset: Student(s)(1): {audio_test_split['labels'].count(1)}")
        print(f"          Total labels: {audio_train_split['labels'].count(0) + audio_train_split['labels'].count(1)+ audio_test_split['labels'].count(0) + audio_test_split['labels'].count(1) }")
        

        
        for metric_for_best_model in list_of_metric_for_best_model:
            for eval_strategy in list_of_eval_strategy:
                for save_strategy in list_of_save_strategy:
                    for load_best_model_at_end in list_of_load_best_model_at_end:
                        for weight_decay in list_of_weight_decay:
                            for num_train_epochs in list_of_num_epochs:
                                for optim in list_of_optim:
                                    for learning_scheduler in list_of_learning_scheduler:
                                        print(f"Model Parameter Tuning Iteration: {model_iteration}")
                                        train_evaluate(count=model_iteration,audio_feature_extractor=audio_feature_extractor,audio_model=audio_model,train_split=audio_train_split,test_split=audio_test_split,learning_scheduler=learning_scheduler,eval_strategy=eval_strategy,save_strategy=save_strategy,load_best_model_at_end=load_best_model_at_end,per_device_eval_batch_size=4,per_device_train_batch_size=4,num_train_epochs=num_train_epochs,optim=optim,)
                                        count += 1
                                        
