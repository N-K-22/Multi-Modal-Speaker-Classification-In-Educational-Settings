#delete once everything is up andr unning, keeps track of different imports in one location to prevent repeats

!pip install torch
!pip install transformers
!pip install librosa

import torch
import glob
import pandas as pd
from transformers import Wav2Vec2FeatureExtractor, AutoModelForSequenceClassification, AutoTokenizer, Wav2Vec2ForSequenceClassification
from transformers import Wav2Vec2ForSequenceClassification

print("Starting the installation and importing steps.....")
%pip install --upgrade pip
%pip install transformers
%pip install pandas
%pip install datasets
!pip install evaluate
!pip install openpyxl
!pip install torch
!pip install transformers[torch]
!pip install accelerate
!pip install transformers[accelerate] 
!pip install -U accelerate
!pip install -U transformers
import transformers
import accelerate 
import pandas as pd
import glob
import numpy as np
import evaluate
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, Trainer, TrainingArguments, AutoModelForSequenceClassification
from datasets import Dataset, concatenate_datasets
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, precision_recall_fscore_support, precision_score, recall_score, f1_score
print("Finished installing and importing.....")