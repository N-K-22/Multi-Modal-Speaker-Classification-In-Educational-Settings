from dataset import train_test_split


def create_dataset_splits(final_dataset):
    split = final_dataset.train_test_split(seed=42)
    print("Training and Testing Components of the dataset are up")
    audio_train_split = split['train']
    audio_test_split = split['test']
    print("Checking that label distribution is proper across the training and testing dataset split")
    print(f"Training dataset: Teacher(0): {audio_train_split['labels'].count(0)}")
    print(f"Training dataset: Student(s)(1): {audio_train_split['labels'].count(1)}")
    print(f"Testing dataset: Teacher(0): {audio_test_split['labels'].count(0)}")
    print(f"Testing dataset: Student(s)(1): {audio_test_split['labels'].count(1)}")
    print(f"Total labels: {audio_train_split['labels'].count(0) + audio_train_split['labels'].count(1)+ audio_test_split['labels'].count(0) + audio_test_split['labels'].count(1) }")
    return audio_train_split, audio_test_split