
###prediction and looking at how it performs
print("Starting Testing for Validation")
truth = []
guess =  []
count = 0
for i in range(29,len(filenames)):

    df = pd.read_excel(filenames[i],skiprows=0,usecols=['Transcript','Speaker Based On Transcript Labels'])
    list_of_transcripts = df.values.tolist()

    
    for index,row in df.iterrows():
        transcript = row['Transcript']
        true_label = row['Speaker Based On Transcript Labels'] 
        tokens = tokenizer(transcript, return_tensors='pt',truncation=True)
        tokens = {k: v.to(trainer.model.device) for k,v in tokens.items()}
        with torch.no_grad(): #going to map out the outputs of the model to see how to handle things --> was recommended to use sigmoid for binary classification
            output = trainer.model(**tokens) 
            print(f"Output for {filenames[i]} with row {row}: \n {output}")
            #print(f"Size: {output.logits.shape}")
            print(f"Logits: {output.logits}") 
            sig = torch.nn.Sigmoid()
            probability = sig(output.logits.squeeze())
            print(f"Sigmoid Probability: {probability}")


            predicted_class_id = torch.argmax(output.logits, axis=-1).item() # Get predicted class id
            predicted_label = id2label[predicted_class_id] # Get predicted label
            print(f"True Label: {true_label}, Predicted Label: {predicted_label}") # Print true and predicted labels
            truth.append(true_label)
            guess.append(predicted_label)
            count+=1
            print(f"Count: {count}")
print("Starting Metric Evaluation")
numerical_guess = []
for i in range(len(guess)):
    if guess[i] == 'TEACHER':
        numerical_guess.append(0)
    if guess[i] == 'STUDENT':
        numerical_guess.append(1)
display_matrix(truth,numerical_guess)
print(classification_report(truth,numerical_guess))



