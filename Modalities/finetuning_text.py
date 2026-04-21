print("Starting the installation and importing steps")
import subprocess

# subprocess.run(["pip", "install", "--upgrade", "pip"], check=True)
# subprocess.run(["pip", "install", "transformers"], check=True)
# subprocess.run(["pip", "install", "pandas"], check=True)
# subprocess.run(["pip", "install", "datasets"], check=True)
# subprocess.run(["pip", "install", "evaluate"], check=True)
# subprocess.run(["pip", "install", "openpyxl"], check=True)
# subprocess.run(["pip", "install", "torch"], check=True)
# subprocess.run(["pip", "install", "transformers[torch]"], check=True)
# subprocess.run(["pip", "install", "accelerate"], check=True)
# subprocess.run(["pip", "install", "transformers[accelerate]"], check=True)
# subprocess.run(["pip", "install", "-U", "accelerate"], check=True)
# subprocess.run(["pip", "install", "-U", "transformers"], check=True)


print("All necessary packages are installed")
print("HERE2")
import transformers
import accelerate 
print(transformers.__version__)
print(accelerate.__version__)
from transformers import AutoTokenizer, Trainer, TrainingArguments
import datasets
import pandas as pd
from datasets import Dataset, concatenate_datasets
import glob
from sklearn.model_selection import train_test_split
import numpy as np
import evaluate
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, precision_recall_fscore_support
import torch
import matplotlib.pyplot as plt
#uncomment lines below if the library does not exist
# subprocess.run(["pip", "uninstall", "transformers", "datasets", "huggingface-hub", "tokenizers", "accelerate", "-y"], check=True)
# subprocess.run(["pip", "install", "--upgrade", "pip", "setuptools", "wheel"], check=True)
# subprocess.run(["pip", "install", "transformers", "datasets", "huggingface-hub", "accelerate", "tokenizers"], check=True)
import sys
import transformers
import datasets
import huggingface_hub
import accelerate
import random
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # use only GPU 0



seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
os.environ["PYTHONHASHSEED"] = str(seed) 
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.cuda.manual_seed_all(seed)



def create_tokens(dataframe): #create tokenizer set up
    return tokenizer(dataframe['Transcript'], padding = 'max_length',truncation=True)

def speaker_labeling(dataframe): 
    return {'labels' : [label for label in dataframe['Speaker Based On Transcript Labels']]}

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

from transformers import AutoModelForSequenceClassification


def compute_metrics(eval_pred):
    #metric = evaluate.load("metric")
    logits, true_labels, loss = eval_pred
    predictions = np.argmax(logits, axis=-1)
    print("Classification Report: ")
    print(classification_report(true_labels,predictions))
    display_matrix(true_labels,predictions)
    
    precision, recall, fscore , discard = precision_recall_fscore_support(y_true=true_labels,y_pred=predictions,average='weighted')  ###change the average parameter to micro but highly unlikely since weighted can accint for any possible imbalances
    stats = {"precision": precision, "recall": recall, "f score": fscore}
    print(f"Loss: {np.mean(loss):.4f}")
    print(f"Accumulated Stats Summary: \n {stats}")
    return stats

def train_evaluate(count,learning_scheduler="reduce_lr_on_plateau",do_train=True,do_eval=True,do_predict=True,eval_strategy='epoch',save_strategy='epoch',load_best_model_at_end='accuracy',per_device_eval_batch_size=16,per_device_train_batch_size=16,weight_decay=0.01,num_train_epochs=15,optim='sgd',schedule_args=None):
    if schedule_args == None:
        training_args = TrainingArguments(output_dir=f"classifier_{count}",include_for_metrics='loss',lr_scheduler_type=learning_scheduler,do_train=do_train,do_eval=do_eval, do_predict=True,eval_strategy=eval_strategy,save_strategy=save_strategy,load_best_model_at_end=load_best_model_at_end,per_device_train_batch_size=per_device_eval_batch_size,per_device_eval_batch_size=per_device_train_batch_size,weight_decay=weight_decay,num_train_epochs=num_train_epochs,optim=optim)
    else:
        training_args = TrainingArguments(output_dir=f"classifier_{count}",save_total_limit=3,include_for_metrics='loss',lr_scheduler_type=learning_scheduler,do_train=do_train,do_eval=do_eval, do_predict=True,eval_strategy=eval_strategy,save_strategy=save_strategy,load_best_model_at_end=load_best_model_at_end,per_device_train_batch_size=per_device_eval_batch_size,per_device_eval_batch_size=per_device_train_batch_size,weight_decay=weight_decay,num_train_epochs=num_train_epochs,optim=optim,lr_scheduler_kwargs=schedule_args)
    trainer = Trainer(model=model,args=training_args,train_dataset = train_split,eval_dataset=test_split,compute_metrics=compute_metrics)
    print(f"Training Arguments: \n {training_args}")
    print("Training has started")
    trainer.train()
    print("Training Evaluation: ")
    trainer.evaluate()
    print("Verify whether it came out")
    print(f"Model Folder: ./trained_model_{count}")
    trainer.save_model(f"./trained_model_{count}")
    print("Starting Testing for Validation")
    truth = []
    guess =  []
    # count = 0
    for i in range((len(filenames)//2),len(filenames)):
        df = pd.read_excel(filenames[i],skiprows=0,usecols=['Transcript','Speaker Based On Transcript Labels'])
        list_of_transcripts = df.values.tolist()   
        for index,row in df.iterrows():
            transcript = row['Transcript']
            true_label = row['Speaker Based On Transcript Labels'] 
            tokens = tokenizer(transcript, return_tensors='pt',truncation=True)
            tokens = {k: v.to(trainer.model.device) for k,v in tokens.items()}
            with torch.no_grad(): 
                sig = torch.nn.Sigmoid()
                probability = sig(output.logits.squeeze())
                predicted_class_id = torch.argmax(output.logits, axis=-1).item() 
                predicted_label = id2label[predicted_class_id] 
                truth.append(true_label)
                guess.append(predicted_label)
    print("Starting Metric Evaluation")
    numerical_guess = []
    for i in range(len(guess)):
        if guess[i] == 'TEACHER':
            numerical_guess.append(0)
        if guess[i] == 'STUDENT':
            numerical_guess.append(1)
    display_matrix(truth,numerical_guess)
    print(classification_report(truth,numerical_guess))
    



if __name__ == '__main__':
    print(f"Python: {sys.version}")
    print(f"Transformers: {transformers.__version__}")
    print(f"Datasets: {datasets.__version__}")
    print(f"HuggingFace Hub: {huggingface_hub.__version__}")
    print(f"Accelerate: {accelerate.__version__}")
    print("Tokenizer set up")
    tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")

    temp_finetuning_dataset = []
    print("Loading in components")
    filenames = glob.glob("processed_data/*.xlsx")

    for i in range(len(filenames)//2): 
        df = pd.read_excel(filenames[i])
        temp_finetuning_dataset.append(Dataset.from_pandas(df)) #converting into a Hugging Face dataset type

    print("Combining dataframes together into a dataset")

    finetuning_dataset = concatenate_datasets(temp_finetuning_dataset) #combine together

    finetuning_dataset = finetuning_dataset.map(create_tokens,batched=True)

    final_dataset = finetuning_dataset.map(speaker_labeling, batched=True)

    print("Dataset is created.....")

    split = final_dataset.train_test_split(seed=42)   #set to default training and test sizes of 0.2 and 0.8 respectively
    print("Training and Testing Components of the dataset are set up")

    print("Defined 2 variables to hold the training and testing splits in the datasets")
    train_split = split['train']
    test_split = split['test']
    print("Setting up labels")

    id2label = {0: "TEACHER", 1: "STUDENT"}
    label2id = {"TEACHER": 0, "STUDENT": 1}
    print(id2label)
    print(label2id)

    print("Setting up models")
    model = AutoModelForSequenceClassification.from_pretrained("google-bert/bert-base-uncased",num_labels=2,id2label=id2label, label2id=label2id)#load in model

    print("Checking that label distribution is proper across the training and testing dataset split")
    print(f"Training dataset: Teacher(0): {train_split['labels'].count(0)}")
    print(f"Training dataset: Student(s)(1): {train_split['labels'].count(1)}")
    print(f"Testing dataset: Teacher(0): {test_split['labels'].count(0)}")
    print(f"Testing dataset: Student(s)(1): {test_split['labels'].count(1)}")
    print(f"Total labels: {train_split['labels'].count(0) + train_split['labels'].count(1)+ test_split['labels'].count(0) +test_split['labels'].count(1) }")

    print("Setting up evaluation metrics")
    count = 5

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
                                        for warmup_step in list_of_warmup_steps:
                                            for decay_steps in list_num_decay_steps:
                                                print(f"Model Parameter Tuning Iteration: {count}")
                                                train_evaluate(count,learning_scheduler=learning_scheduler,do_train=True,do_eval=True,do_predict=True,eval_strategy=eval_strategy,save_strategy=save_strategy,load_best_model_at_end=load_best_model_at_end,per_device_eval_batch_size=16,per_device_train_batch_size=16,weight_decay=weight_decay,num_train_epochs=num_train_epochs,optim=optim,schedule_args={"num_warmup_steps":warmup_step,"num_decay_steps":decay_steps,})
                                                count+=1
                                    else:
                                        print(f"Model Parameter Tuning Iteration: {count}")
                                        train_evaluate(count,learning_scheduler=learning_scheduler,do_train=True,do_eval=True,do_predict=True,eval_strategy=eval_strategy,save_strategy=save_strategy,load_best_model_at_end=load_best_model_at_end,per_device_eval_batch_size=16,per_device_train_batch_size=16,weight_decay=weight_decay,num_train_epochs=num_train_epochs,optim=optim)
                                        count+=1


