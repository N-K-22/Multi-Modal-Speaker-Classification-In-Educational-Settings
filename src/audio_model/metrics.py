split = final_dataset.train_test_split(seed=42)
print("Training and Testing Components of the dataset are up")
#2 variables defined in train and test splits of the dataset

audio_train_split = split['train']
audio_test_split = split['test']
#print(f"Audio train: {audio_train_split}")
#display(audio_train_split["input_values"])
#print(f"Audio Test: {audio_test_split}")
print("Checking that label distribution is proper across the training and testing dataset split")
print(f"Training dataset: Teacher(0): {audio_train_split['labels'].count(0)}")
print(f"Training dataset: Student(s)(1): {audio_train_split['labels'].count(1)}")
print(f"Testing dataset: Teacher(0): {audio_test_split['labels'].count(0)}")
print(f"Testing dataset: Student(s)(1): {audio_test_split['labels'].count(1)}")
print(f"Total labels: {audio_train_split['labels'].count(0) + audio_train_split['labels'].count(1)+ audio_test_split['labels'].count(0) + audio_test_split['labels'].count(1) }")
