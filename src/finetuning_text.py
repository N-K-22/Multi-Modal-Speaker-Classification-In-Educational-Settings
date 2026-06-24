from transformers import AutoTokenizer, Trainer, TrainingArguments, AutoModelForSequenceClassification
import pandas as pd
from sklearn.metrics import classification_report
from datasets import Dataset, concatenate_datasets
import glob
import numpy as np
import torch
import random
import os
import logging
import sys
import argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', )))
from src.terminal_tracking import PrintToLogger
from src.metrics import display_matrix, compute_metrics




def create_tokens(dataframe): 
    return tokenizer(dataframe['Transcript'], padding = 'max_length',truncation=True)

def speaker_labeling(dataframe): 
    return {'labels' : [label for label in dataframe['Speaker Based On Transcript Labels']]}



def train_evaluate(count,learning_scheduler="reduce_lr_on_plateau",do_train=True,do_eval=True,do_predict=True,eval_strategy='epoch',save_strategy='epoch',load_best_model_at_end='accuracy',per_device_eval_batch_size=16,per_device_train_batch_size=16,weight_decay=0.01,num_train_epochs=15,optim='sgd',schedule_args=None):
    if schedule_args == None:
        training_args = TrainingArguments(output_dir=f"classifier_{count}",include_for_metrics='loss',lr_scheduler_type=learning_scheduler,do_train=do_train,do_eval=do_eval, do_predict=True,eval_strategy=eval_strategy,save_strategy=save_strategy,load_best_model_at_end=load_best_model_at_end,per_device_train_batch_size=per_device_eval_batch_size,per_device_eval_batch_size=per_device_train_batch_size,weight_decay=weight_decay,num_train_epochs=num_train_epochs,optim=optim)
    else:
        training_args = TrainingArguments(output_dir=f"classifier_{count}",save_total_limit=3,include_for_metrics='loss',lr_scheduler_type=learning_scheduler,do_train=do_train,do_eval=do_eval, do_predict=True,eval_strategy=eval_strategy,save_strategy=save_strategy,load_best_model_at_end=load_best_model_at_end,per_device_train_batch_size=per_device_eval_batch_size,per_device_eval_batch_size=per_device_train_batch_size,weight_decay=weight_decay,num_train_epochs=num_train_epochs,optim=optim,lr_scheduler_kwargs=schedule_args)
    trainer = Trainer(model=model,args=training_args,train_dataset = train_split,eval_dataset=test_split,compute_metrics=compute_metrics)
    print(f"[TRAIN] Training Arguments: \n {training_args}")
    print("[TRAIN] Training has started")
    trainer.train()
    print("[TRAIN] Training Evaluation: ")
    trainer.evaluate()
    print(f"[MODEL] Saved Model Folder: ./trained_model_{count}")
    trainer.save_model(f"./trained_model_{count}")
    print("------------------------------------------------")
    print("[VERIFICATION] Starting Testing for Validation")
    truth = []
    guess =  []
    for i in range((len(filenames)//2),len(filenames)): 
        df = pd.read_excel(filenames[i],skiprows=0,usecols=['Transcript','Speaker Based On Transcript Labels'])
        for __ ,row in df.iterrows():
            transcript = row['Transcript']
            true_label = row['Speaker Based On Transcript Labels'] 
            tokens = tokenizer(transcript, return_tensors='pt',truncation=True)
            tokens = {k: v.to(trainer.model.device) for k,v in tokens.items()}
            with torch.no_grad(): 
                output = trainer.model(**tokens) 
                predicted_class_id = torch.argmax(output.logits, axis=-1).item() 
                predicted_label = id2label[predicted_class_id] 
                truth.append(true_label)
                guess.append(predicted_label)
    print("[VERIFICATION] Starting Metric Evaluation")
    numerical_guess = []
    for i in range(len(guess)):
        if guess[i] == 'TEACHER':
            numerical_guess.append(0)
        if guess[i] == 'STUDENT':
            numerical_guess.append(1)
    display_matrix(truth,numerical_guess)
    print(classification_report(truth,numerical_guess))
    



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-s","--seed",default=42,type=int,help="Defaults to a seed value of 42")
    parser.add_argument("-f","--file",type=str,default="logging.txt",help="Please Include Filename for Logging Outputs Asynchronously")
    parser.add_argument("-c","--model-iteration",type=int,default=0,help="Please Include the Model Iteration as an Integer")

    args = parser.parse_args()

    log_filename = args.file
    count = args.model_iteration
    print("Verifying Proper Environment and Finetuning Set Up for Reproducibility")
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed) 
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # use only GPU 0
    
    
    sys.stdout = PrintToLogger(sys.stdout)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s',handlers=[logging.FileHandler(log_filename, mode='w'),logging.StreamHandler(sys.stdout)])
    print("[TOKENIZER] Tokenizer set up")
    tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")

    temp_finetuning_dataset = []
    print("[DATASET] Loading in components")
    filenames = glob.glob("processed_data/*.xlsx")

    for i in range(len(filenames)//2): #only processing half of the files to get it ready for downstream tasks
        df = pd.read_excel(filenames[i])
        temp_finetuning_dataset.append(Dataset.from_pandas(df)) #converting into a Hugging Face dataset type

    print("[DATASET] Combining dataframes together into a dataset")

    finetuning_dataset = concatenate_datasets(temp_finetuning_dataset) #combine together

    finetuning_dataset = finetuning_dataset.map(create_tokens,batched=True)

    final_dataset = finetuning_dataset.map(speaker_labeling, batched=True)

    print("[DATASET] Dataset is created.....")

    split = final_dataset.train_test_split(seed=42)   #set to default training and test sizes of 0.2 and 0.8 respectively
    print("[DATASET] Training and Testing Components of the dataset are set up")

    print("[DATASET] Defined 2 variables to hold the training and testing splits in the datasets")
    train_split = split['train']
    test_split = split['test']
    print("[LABEL] Setting up labels: ")
    id2label = {0: "TEACHER", 1: "STUDENT"}
    label2id = {"TEACHER": 0, "STUDENT": 1}
    print(f"      {id2label}")
    print(f"      {label2id}")
    print("[MODEL] Setting up models")
    model = AutoModelForSequenceClassification.from_pretrained("google-bert/bert-base-uncased",num_labels=2,id2label=id2label, label2id=label2id)#load in model
    print("[DATASET] Checking that label distribution is proper across the training and testing dataset split")
    print(f"          Training dataset: Teacher(0): {train_split['labels'].count(0)}")
    print(f"          Training dataset: Student(s)(1): {train_split['labels'].count(1)}")
    print(f"          Testing dataset: Teacher(0): {test_split['labels'].count(0)}")
    print(f"          Testing dataset: Student(s)(1): {test_split['labels'].count(1)}")
    print(f"          Total labels: {train_split['labels'].count(0) + train_split['labels'].count(1)+ test_split['labels'].count(0) +test_split['labels'].count(1) }")

    print("[MODEL] Setting up evaluation metrics")
    list_of_metric_for_best_model = ['loss']
    list_of_eval_strategy = ['epoch',]
    list_of_save_strategy = ['epoch']
    list_of_load_best_model_at_end = ['accuracy']
    list_of_weight_decay =[0.01,0.5,1e-5]
    list_of_num_epochs = [15,25]
    list_of_optim = ['sgd']
    list_of_learning_scheduler = ['reduce_lr_on_plateau','linear']

    for metric_for_best_model in list_of_metric_for_best_model:
        for eval_strategy in list_of_eval_strategy:
            for save_strategy in list_of_save_strategy:
                for load_best_model_at_end in list_of_load_best_model_at_end:
                    for weight_decay in list_of_weight_decay:
                        for num_train_epochs in list_of_num_epochs:
                            for optim in list_of_optim:
                                for learning_scheduler in list_of_learning_scheduler:
                                    if learning_scheduler == "warmup_stable_decay":
                                        print(f"Model Parameter Tuning Iteration: {count}")
                                        train_evaluate(count,learning_scheduler=learning_scheduler,do_train=True,do_eval=True,do_predict=True,eval_strategy=eval_strategy,save_strategy=save_strategy,load_best_model_at_end=load_best_model_at_end,per_device_eval_batch_size=16,per_device_train_batch_size=16,weight_decay=weight_decay,num_train_epochs=num_train_epochs,optim=optim,schedule_args={"num_warmup_steps":warmup_step,"num_decay_steps":decay_steps,})
                                        count+=1
                                    else:
                                        print(f"Model Parameter Tuning Iteration: {count}")
                                        train_evaluate(count,learning_scheduler=learning_scheduler,do_train=True,do_eval=True,do_predict=True,eval_strategy=eval_strategy,save_strategy=save_strategy,load_best_model_at_end=load_best_model_at_end,per_device_eval_batch_size=16,per_device_train_batch_size=16,weight_decay=weight_decay,num_train_epochs=num_train_epochs,optim=optim)
                                        count+=1


