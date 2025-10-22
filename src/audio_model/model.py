!pip install soundfile
import soundfile as sf

###prediction and looking at how it performs
print("Starting Testing for Validation")
truth = []
guess =  []
count = 0

def get_speaker_truth(filepath):
    split = filepath.split("SPEAKER",1)
    return split[1][0]

for i in range(500,len(wav_files)):
        try:
            audio_path = wav_files[i]
            audio, samplerate = sf.read(audio_path)
                # Ensure audio is a numpy array and flatten if necessary
            audio = np.array(audio)
            tokens = audio_feature_extractor(audio, return_tensors='pt',truncation=True, max_length=16000,sampling_rate=22050)
            tokens = {k: v.to(audio_trainer.model.device) for k,v in tokens.items()}
            with torch.no_grad(): #going to map out the outputs of the model to see how to handle things --> was recommended to use sigmoid for binary classification
                true_label = get_speaker_truth(wav_files[i])
                output = audio_trainer.model(**tokens) 
                print(f"Logits: {output.logits}") 
                sig = torch.nn.Sigmoid()
                probability = sig(output.logits.squeeze())
                print(f"Sigmoid Probability: {probability}")
                predicted_class_id = torch.argmax(output.logits, axis=-1).item() # Get predicted class id
                predicted_label = id2label[predicted_class_id] # Get predicted label
                print(f"True Label: {true_label}, Predicted Label: {predicted_label}") # Print true and predicted labels
                truth.append(int(true_label))
                guess.append(predicted_label)
                count+=1
                print(f"Count: {count}")
        except Exception as e:
                print(f"Error for {wav_files[i]}: {e}")
        
            
print("Starting Metric Evaluation")
numerical_guess = []
for i in range(len(guess)):
    if guess[i] == 'TEACHER':
        numerical_guess.append(0)
    if guess[i] == 'STUDENT':
        numerical_guess.append(1)
display_matrix(truth,numerical_guess)
print(classification_report(truth,numerical_guess))