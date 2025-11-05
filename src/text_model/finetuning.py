from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer
import numpy as np
import sys
import os


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.metrics.performance import blue_colored_display_performance,  statistics
from src.text_model.dataset_preparation import Text_Dataset


class TextModelFinetuned():

    def __init__(self):
        self.id2label = {0: "TEACHER", 1: "STUDENT"}
        self.label2id = {"TEACHER": 0, "STUDENT": 1}
        print("Setting up models....")
        self.model = AutoModelForSequenceClassification.from_pretrained("google-bert/bert-base-cased",num_labels=2,id2label=self.id2label, label2id=self.label2id)#load in model
        self.text_model_components = Text_Dataset()

    def compute_metrics(self,eval_pred):
        logits, true_labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        blue_colored_display_performance(true_labels,predictions)
        stats = statistics(y_true=true_labels,y_pred=predictions,average='weighted')  ###change the average parameter to micro but highly unlikely since weighted can accint for any possible imbalances
        print(f"Accumulated Stats Summary: \n {stats}")
        return stats
    
    def model_setup(self):
        #set up training
        train_split, test_split = self.text_model_components.dataset_splitting()
        print("Setting up the training arguments and trainer......")
        training_args = TrainingArguments(output_dir="text_classifier",eval_strategy="epoch",save_strategy="epoch",load_best_model_at_end='accuracy',per_device_train_batch_size=16,per_device_eval_batch_size=16,weight_decay=0.01)
        self.trainer = Trainer(model=self.model,args=training_args,train_dataset = train_split,eval_dataset=test_split,tokenizer=self.text_model_components.tokenizer,compute_metrics=self.compute_metrics)
    
    def run_model(self):
        print("Training has started....")
        self.trainer.train()
        print(f"Training Evaluation:\n{self.trainer.evaluate()} ")
        print("Verify whether it came out.....")
        print(self.trainer.evaluate())
        self.trainer.save_model("./text_finetuned_model")
        print("Finished setting up model in ./TextEmbedding/text_finetuned_model ....")
    
if __name__ == "__main__":
    model = TextModelFinetuned()
    model.model_setup()
    model.run_model()