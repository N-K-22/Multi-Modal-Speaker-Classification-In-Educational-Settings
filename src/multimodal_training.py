import torch
import torch.nn as nn
import sys
import os
import glob
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import numpy as np
import random
import re
import librosa
import pandas as pd
import noisereduce as nr
import logging
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', )))
from src.metrics import display_matrix
from src.multimodal_model import TransformerMultiModal
from src.gpu_storage import get_freer_gpu
from src.terminal_tracking import PrintToLogger
import argparse






class Encoder_MultiModalTraining():
    def __init__(self, audio_encoder, audio_tokenizer, text_encoder, text_tokenizer,
                 audio_dim, text_dim, fusion_dim, num_classes=2):
        self.best_val_loss = float('inf')
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Device: {self.device}")
        self.model = TransformerMultiModal(audio_encoder, audio_tokenizer, text_encoder, text_tokenizer,audio_dim, text_dim, fusion_dim).to(self.device)

        self.optimizer = torch.optim.AdamW([
            {'params': self.model.fusion_classifier.parameters(), 'lr': 3e-4},
            {'params': self.model.audio_encoder.encoder.layers[-2:].parameters(), 'lr': 1e-5},
            {'params': self.model.text_encoder.encoder.layer[-2:].parameters(), 'lr': 1e-5},
        ])
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=2, factor=0.5
        )
        self.criterion = nn.CrossEntropyLoss()

    def get_labels(self, filepaths):
        label = []
        for file in filepaths:
            match = re.search(r'_SPEAKER(\d+)', file)
            if match:
                label.append(int(match.group(1)))
            else:
                raise ValueError(f"Could not parse speaker label from filename: {file}")
        return label


    def get_audio_text_pair(self, audio_file_name,sr=16000):
        row_match = re.search(r'ROW(\d+)', audio_file_name)
        file_match = re.search(r'ed_wav/(\d+)/', audio_file_name)

        if not row_match or not file_match:
            print(f"[WARN] Could not parse row/file from path: {audio_file_name}")
            return {"audio": None, "sr": 16000, "transcript": None}

        row = int(row_match.group(1))
        file_number = int(file_match.group(1))

        transcript_file = f"labeled_data/processed_data_combined_{file_number}_processed_data.xlsx"
        df = pd.read_excel(transcript_file, usecols=["Transcript"])
        transcript = df.iloc[row]["Transcript"]
       
        try:
            audio_array, sr = librosa.load(str(audio_file_name), sr=16000)
            if np.max(np.abs(audio_array)) < 1e-4:
                reduced_noise_audio = audio_array
            else:
                reduced_noise_audio = nr.reduce_noise(y=audio_array, sr=sr)
        except Exception as e:
            reduced_noise_audio = None

        return {"audio": reduced_noise_audio, "sr": sr, "transcript": transcript}

    def train_model(self, train_list, validate_list, num_epoch, model_count):
        train_label = self.get_labels(train_list)
        validate_label = self.get_labels(validate_list)

        if debug_status:
            print("[DEBUG] Sanity check: first 3 training pairs ===")
            for f in train_list[:3]:
                pair = self.get_audio_text_pair(f)
                print(f"  File: {f}")
                print(f"  Transcript: {pair['transcript']}")
                print(f"  Audio loaded: {pair['audio'] is not None}")

        for epoch in range(num_epoch):
            self.model.train()
            self.set_encoder_train_mode()
            total_loss = 0
            count = 0
            training_truth = []
            training_pred = []
            train_skip = 0
            gradient_values = []

            for audio_file, label in zip(train_list, train_label):
                if count % 1000 == 0:
                    print(f"[DEBUG] Iteration {count} of {len(train_list)}")
                if count % 50 == 0:
                    torch.cuda.empty_cache()
                count += 1
                dictionary_inputs = self.get_audio_text_pair(audio_file_name=audio_file)
                if dictionary_inputs["audio"] is not None:
                    label_tensor = torch.tensor([label], dtype=torch.long).to(self.device)
                    training_truth.append(label)
                    self.optimizer.zero_grad()
                    logits = self.model(dictionary_inputs["audio"], dictionary_inputs["transcript"],dictionary_inputs['sr'])
                    loss = self.criterion(logits, label_tensor)
                    weight_before = self.model.fusion_classifier[0].weight.detach().clone()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], max_norm=1.0)
                    gradient_values.append(self.model.fusion_classifier[0].weight.grad.abs().mean().item())
                    self.optimizer.step()
                    total_loss += loss.detach().item()
                    if debug_status == 1:
                        print(f"[DEBUG] Weight Change: {torch.norm(self.model.fusion_classifier[0].weight.detach().clone() - weight_before).item()}")
                    self.optimizer.zero_grad()
                    predicted_class_id = torch.argmax(logits, axis=-1).item()
                    training_pred.append(predicted_class_id)
                else:
                    train_skip += 1

            print(f"[MODEL TRAINING] EPOCH: {epoch}")
            print(f"[MODEL TRAINING] Skipped files in training: {train_skip}")
            print(f"[MODEL TRAINING] Average Gradient: {np.mean(gradient_values)}, Non-Zero Step: {sum(g > 0 for g in gradient_values)}")
            print(f"[MODEL TRAINING] Training Loss: {total_loss / len(training_pred)}")
            print(f"[MODEL TRAINING] Classification Report: {classification_report(training_truth, training_pred)}")
            print("[MODEL TRAINING] Training Information")
            tn, fp, fn, tp = confusion_matrix(training_truth, training_pred).ravel()
            print(f"\n[MODEL TRAINING] True Negatives (TN): {tn}")
            print(f"[MODEL TRAINING] False Positives (FP): {fp}")
            print(f"[MODEL TRAINING] False Negatives (FN): {fn}")
            print(f"[MODEL TRAINING] True Positives (TP): {tp}")

            self.model.eval()
            validation_truth = []
            validation_pred = []
            total_validation_loss = 0
            val_skip = 0

            with torch.no_grad():
                for audio_file, label in zip(validate_list, validate_label):
                    dictionary_inputs = self.get_audio_text_pair(audio_file_name=audio_file)
                    if dictionary_inputs["audio"] is None:
                        val_skip += 1
                    else:
                        output = self.model(
                            dictionary_inputs["audio"],
                            dictionary_inputs["transcript"],
                            dictionary_inputs['sr']
                        )
                        label_tensor = torch.tensor([label], dtype=torch.long).to(self.device)
                        validation_loss = self.criterion(output, label_tensor)
                        total_validation_loss += validation_loss.detach().item()
                        predicted_class_id = torch.argmax(output, axis=-1).item()
                        validation_pred.append(predicted_class_id)
                        validation_truth.append(label)

            avg_val_loss = total_validation_loss / len(validation_pred)
            print(f"[MODEL VALIDATION] Validation Loss: {avg_val_loss}")
            print(f"[MODEL VALIDATION] Classification Report: {classification_report(validation_truth, validation_pred)}")
            print(f"[MODEL VALIDATION] Skipped Files during Evaluation: {val_skip}")
            print("[MODEL VALIDATION] Validation Information")
            tn, fp, fn, tp = confusion_matrix(validation_truth, validation_pred).ravel()
            print(f"\n[MODEL VALIDATION] True Negatives (TN): {tn}")
            print(f"[MODEL VALIDATION] False Positives (FP): {fp}")
            print(f"[MODEL VALIDATION] False Negatives (FN): {fn}")
            print(f"[MODEL VALIDATION] True Positives (TP): {tp}")

            self.scheduler.step(avg_val_loss)

            if avg_val_loss < self.best_val_loss:
                self.best_val_loss = avg_val_loss
                torch.save(self.model.state_dict(), f"MM_test2_{model_count}_best.pt")
                print(f"[MODEL TRAINING] Best model saved at epoch {epoch} with val loss {avg_val_loss:.4f}")

        print(f"[MODEL] Model saved to MM_{model_count}.pt")

    def set_encoder_train_mode(self):
        for i, layer in enumerate(self.model.audio_encoder.encoder.layers):
            if i < len(self.model.audio_encoder.encoder.layers) - 2:
                layer.eval()
        for i, layer in enumerate(self.model.text_encoder.encoder.layer):
            if i < len(self.model.text_encoder.encoder.layer) - 2:
                layer.eval()

    def evaluate_model(self, audio_list):
        truth = self.get_labels(audio_list)
        self.model.eval()
        gl_truth_labels = []
        pred = []
        for audio_file, gl_label in zip(audio_list, truth):
            with torch.no_grad():
                dictionary_inputs = self.get_audio_text_pair(audio_file_name=audio_file)
                if dictionary_inputs["audio"] is None:
                    continue
                output = self.model(dictionary_inputs["audio"], dictionary_inputs["transcript"], dictionary_inputs['sr'] )
                predicted_class_id = torch.argmax(output, axis=-1).item()
                pred.append(predicted_class_id)
                gl_truth_labels.append(gl_label)
        display_matrix(gl_truth_labels, pred)




if __name__ == "__main__":
    parser = parser = argparse.ArgumentParser()
    parser.add_argument("-s","--seed",default=42,type=int,help="Defaults to a seed value of 42")
    parser.add_argument("-f","--file",type=str,default="logging.txt",help="Please Include Filename for Logging Outputs Asynchronously")
    parser.add_argument("-debug","--debug-status",type=int,default=0,help="Please Include Debug Status as Either 0 or 1")
    parser.add_argument("-c","--model-iteration",type=int,default=0,help="Please Include the Model Iteration as an Integer")
    parser.add_argument("-d","--dataset-directory",type=str,default="",help="Include Directory as a String Otherwise Defaulting to Other Mechanisms for Dataset Creation")
    parser.add_argument("-audio-extractor", "--audio-feature-extractor",type=str,help="Audio Feature Extractor Must Be Included")
    parser.add_argument("-text-extractor", "--text-feature-extractor",type=str,help="Text Feature Extractor Must Be Included")
    parser.add_argument("-audio-model", "--audio-model-name",type=str,help="Audio Model Must Be Included")
    parser.add_argument("-text-model", "--text-model-name",type=str,help="Text Model Must Be Included")
    args = parser.parse_args()

    debug_status = args.debug_status
    log_filename = args.file
    model_iteration = args.model_iteration
    audio_feature_extractor = args.audio_feature_extractor
    text_feature_extractor = args.text_feature_extractor
    audio_finetuned_name = args.audio_model_name
    list_audio = args.dataset_directory
    text_finetuned_name = args.text_model_name



    logging.basicConfig(level=logging.INFO,format='%(asctime)s - %(message)s',handlers=[logging.FileHandler(log_filename, mode='w'),logging.StreamHandler(sys.stdout)])
    sys.stdout = PrintToLogger(sys.stdout)
    seed = args.seed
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

    

    random.shuffle(list_audio)
    train_end = int(len(list_audio) * 0.7)
    val_end = int(len(list_audio) * 0.85)
    train_list = list_audio[:train_end]
    validate_list = list_audio[train_end:val_end]
    test_list = list_audio[val_end:]

    print(f"[DATASET] Split sizes — train: {len(train_list)}, val: {len(validate_list)}, test: {len(test_list)}")

    
    list_fusion_dim = [256, 512, 768, 1024]
    for fusion_dim in list_fusion_dim:
        print(f"[MODEL] Running Model for {fusion_dim} Fusion Dimensions")
        trainer = Encoder_MultiModalTraining(audio_encoder=audio_finetuned_name,audio_tokenizer=audio_feature_extractor,text_encoder=text_finetuned_name, text_tokenizer=text_feature_extractor,audio_dim=768,text_dim=768,fusion_dim=fusion_dim)
        trainer.train_model(train_list, validate_list, 15, model_iteration)
        print("[TRAIN] Training Complete")
        trainer.evaluate_model(test_list)
        print("[VERIFICATION] Finished Running Model")
        model_iteration += 1