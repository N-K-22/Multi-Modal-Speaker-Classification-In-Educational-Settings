def create_tokens(dataframe): #create tokenizer set up
    return tokenizer(dataframe['Transcript'], padding = 'max_length',truncation=True)

def speaker_labeling(dataframe):
    return {'labels' : [label for label in dataframe['Speaker Based On Transcript Labels']]}



print("Loading in components.....")
temp_finetuning_dataset = []
filenames = glob.glob("processed_data/*.xlsx")
for i in range(len(filenames)):
    df = pd.read_excel(filenames[i])
    temp_finetuning_dataset.append(Dataset.from_pandas(df)) #converting into a Hugging Face dataset

print("Combining dataframes together to create a dataset....")
finetuning_dataset = concatenate_datasets(temp_finetuning_dataset) #combine together
finetuning_dataset = finetuning_dataset.map(create_tokens,batched=True)
final_dataset = finetuning_dataset.map(speaker_labeling, batched=True)
split = final_dataset.train_test_split(seed=42)   #set to default training and test sizes of 0.2 and 0.8 respectively
print("Dataset is split into training and testing partitions.....")

print("Training and Testing Components of the dataset are set up. Time to verify the counts....")
print("Defined 2 variables to hold the training and testing splits in the datasets")
train_split = split['train']
test_split = split['test']


print("Setting up labels.....")
id2label = {0: "TEACHER", 1: "STUDENT"}
label2id = {"TEACHER": 0, "STUDENT": 1}
print(id2label)
print(label2id)
print("Checking that label distribution is proper across the training and testing dataset split")
print(f"Training dataset: Teacher(0): {train_split['labels'].count(0)}")
print(f"Training dataset: Student(s)(1): {train_split['labels'].count(1)}")
print(f"Testing dataset: Teacher(0): {test_split['labels'].count(0)}")
print(f"Testing dataset: Student(s)(1): {test_split['labels'].count(1)}")
print(f"Total labels: {train_split['labels'].count(0) + train_split['labels'].count(1)+ test_split['labels'].count(0) +test_split['labels'].count(1) }")
