tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-cased")
print("Setting up models....")
model = AutoModelForSequenceClassification.from_pretrained("google-bert/bert-base-cased",num_labels=2,id2label=id2label, label2id=label2id)#load in model



def compute_metrics(eval_pred):
    #metric = evaluate.load("metric")
    logits, true_labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    print("Classification Report: ")
    print(classification_report(true_labels,predictions))
    display_matrix(true_labels,predictions)
    
    precision, recall, fscore , discard = precision_recall_fscore_support(y_true=true_labels,y_pred=predictions,average='weighted')  ###change the average parameter to micro but highly unlikely since weighted can accint for any possible imbalances
    #can do average of none if I want to calculate for each label but it might not be as useful if i already have the classification report set up
    stats = {"precision": precision, "recall": recall, "f score": fscore}
    print(f"Accumulated Stats Summary: \n {stats}")
    return stats




#set up training
print("Setting up the training arguments and trainer......")
training_args = TrainingArguments(output_dir="text_classifier",eval_strategy="epoch",save_strategy="epoch",load_best_model_at_end='accuracy',per_device_train_batch_size=16,per_device_eval_batch_size=16,weight_decay=0.01)
trainer = Trainer(model=model,args=training_args,train_dataset = train_split,eval_dataset=test_split,tokenizer=tokenizer,compute_metrics=compute_metrics)

print("Training has starteds....")
trainer.train()

print(f"Training Evaluation:\n{trainer.evaluate()} ")


print("Verify whether it came out.....")
print(trainer.evaluate())

trainer.save_model("./text_finetuned_model")
print("Finished setting up model in ./TextEmbedding/text_finetuned_model ....")
    