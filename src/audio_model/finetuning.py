from transformers import Wav2Vec2ForSequenceClassification, TrainingArguments, Trainer, Wav2Vec2FeatureExtractor
import evaluate
import numpy as np
from audio_model.processing import preprocess_logits_for_metrics, compute_metrics, label2id, id2label
from audio_model.metrics import create_dataset_splits
import sys
import os


def finetuning(folder_path,dataset):
    audio_test_split, audio_train_split = create_dataset_splits(final_dataset=dataset)
    audio_model = Wav2Vec2ForSequenceClassification.from_pretrained("facebook/wav2vec2-base",num_labels=2, label2id=label2id, id2label=id2label)
    audio_training_args = TrainingArguments(output_dir="audio_classifier",eval_strategy="epoch",save_strategy="epoch",load_best_model_at_end='accuracy',per_device_train_batch_size=4,per_device_eval_batch_size=4,weight_decay=0.01,eval_accumulation_steps = 1,gradient_accumulation_steps=2,learning_rate=1e-5,num_train_epochs=10,warmup_steps=100, dataloader_num_workers=4,fp16=True,gradient_checkpointing=True)
    audio_feature_extractor = Wav2Vec2FeatureExtractor(feature_size=1,sampling_rate=22050, padding_value=0.0, do_normalize=True, return_attention_mask=False)
    audio_trainer = Trainer(model=audio_model,args=audio_training_args,train_dataset=audio_train_split,eval_dataset=audio_test_split,compute_metrics=compute_metrics, processing_class=audio_feature_extractor,preprocess_logits_for_metrics=preprocess_logits_for_metrics) 
    audio_trainer.train()
    print(audio_trainer.evaluate())
    audio_trainer.save_model(folder_path)

if __name__ == "__main__":
    
    folder_path = "./audio_trained_model"
    finetuning(folder_path=folder_path,dataset=dataset)
    if os.path.isdir(folder_path):
        print("Success in  creating folder")