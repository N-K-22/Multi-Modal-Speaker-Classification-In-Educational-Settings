import glob
import librosa
wav_files = glob.glob("processed_wav/*/*.wav")
#print(wav_files)
dataset_dict = []


def prepare_dataset(filepath):
    try:
        audio_data, sample_rate = librosa.load(filepath)
        if sample_rate != 22050:
            print(f"Sample rates did not notch: Original SR: {sample_rate}")
            try:
                #audio_array = librosa.resample(audio_data, orig_sr=sample_rate, target_sr=44100)
                audio_array = librosa.resample(audio_data,orig_sr=sample_rate, target_sr=22050)
            except Exception as e:
                print(f"[ERROR] {e}")
        else:
            audio_array = audio_data
        return {"audio":audio_array, "fs":sample_rate,"speaker":get_speaker(filepath)}
    except Exception as e:
        #print("failed")
        print(e)
        return None
count = 0
for i in range(int(len(wav_files)/3)):
    value = prepare_dataset(wav_files[i])
    if value != None:
        dataset_dict.append(value)
    else:
        count += 1        
print(f"Number of components: {len(dataset_dict)}")
print(count)

def get_speaker(filepath):
    temp = filepath.split("SPEAKER",1)
    print(temp[1][0])
    return temp[1][0]


def preprocess_logits_for_metrics(logits, labels):
    """
    Original Trainer may have a memory leak. 
    This is a workaround to avoid storing too many tensors that are not needed.
    """
    pred_ids = torch.argmax(logits, dim=-1)
    return pred_ids, labels
import glob
import matplotlib.pyplot as plt
def compute_metrics(eval_pred):
    #metric = evaluate.load("metric")
    pred, true_labels = eval_pred
    predictions = pred[0]
    print("Classification Report: ")
    print(classification_report(true_labels,predictions)) #recommend if it causes memory errors
    display_matrix(true_labels,predictions) #recomment if needed
    print(eval_pred)
    precision, recall, fscore , discard = precision_recall_fscore_support(y_true=true_labels,y_pred=predictions,average='weighted',zero_division=1)  ###change the average parameter to micro but highly unlikely since weighted can accint for any possible imbalances
    #can do average of none if I want to calculate for each label but it might not be as useful if i already have the classification report set up
    stats = {"precision": precision, "recall": recall, "f score": fscore}
    print(f"Accumulated Stats Summary: \n {stats}")
    return stats

label2id = {"TEACHER":0, "STUDENT": 1}
id2label = {0:"TEACHER", 1:"STUDENT"}

print(f"Labels : {label2id}")
print(f"ID: {id2label}")



def preprocess_function(examples):
    audio_arrays = examples["audio"]  # List of audio arrays
    inputs = audio_feature_extractor(
        audio_arrays,
        sampling_rate=22050,
        max_length=50000,
        #truncation=True,
 #       padding="max_length",  # Make sure everything has same length
        padding=True,  # pad to longest in batch
        truncation=True  # still prevents overlong clips
    )

    return {
        "input_values": inputs["input_values"],
        "labels": [int(lbl) for lbl in examples["speaker"]]
    }


from datasets import Audio

def speaker_labeling(dataframe):
    label = []
    for speaker in dataframe['labels']:
        label.append(int(speaker))
    return {'labels' : label}

temp_dataset = Dataset.from_list(dataset_dict)
final_dataset = temp_dataset.map(preprocess_function, remove_columns=["audio", "speaker","fs"],batched=True)
final_dataset = final_dataset.map(speaker_labeling,batched=True)
print(final_dataset)
print(set(final_dataset['labels']))
