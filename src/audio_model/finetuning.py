from transformers import Wav2Vec2ForSequenceClassification, TrainingArguments, Trainer
import evaluate
import numpy as np

#model and training arguments set up



audio_model = Wav2Vec2ForSequenceClassification.from_pretrained("facebook/wav2vec2-base",num_labels=2, label2id=label2id, id2label=id2label)

audio_training_args = TrainingArguments(output_dir="audio_classifier",eval_strategy="epoch",save_strategy="epoch",load_best_model_at_end='accuracy',per_device_train_batch_size=4,per_device_eval_batch_size=4,weight_decay=0.01,eval_accumulation_steps = 1,gradient_accumulation_steps=2,learning_rate=1e-5,num_train_epochs=10,warmup_steps=100, dataloader_num_workers=4,fp16=True,gradient_checkpointing=True)
audio_trainer = Trainer(model=audio_model,args=audio_training_args,train_dataset=audio_train_split,eval_dataset=audio_test_split,compute_metrics=compute_metrics, processing_class=audio_feature_extractor,preprocess_logits_for_metrics=preprocess_logits_for_metrics)#,ignore_mismatched_sizes=True) #callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]




audio_trainer.train()

print(audio_trainer.evaluate())
audio_trainer.save_model("./audio_trained_model")
