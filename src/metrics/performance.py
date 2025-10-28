import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, precision_score, recall_score, f1_score
import numpy as np
import sys

def vridis_colored_display_performace(truth,predictions):
    print("Visualization Begins")
    cm = confusion_matrix(truth, predictions)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Teacher","Student"])
    disp.plot(cmap='viridis',xticks_rotation='horizontal')
    plt.title("Confusion Matrix for Speaker Classification")
    plt.show()
    print(f"Description:")
    print("if predicted is teacher and actual is teacher then actual is teacher then it is a true positive")
    print("if predicted is teacher but actual is student then it is a false negative")
    print("if predicted is student but actual is student then it is a true negative")
    print("if predicted is student but actual is teacher then it is a false positive")


def blue_colored_display_performance(truth,predictions):
    print("Visualization Begins\n")
    cm = confusion_matrix(truth, predictions)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Teacher","Student"])
    disp.plot(cmap='Blues',xticks_rotation='horizontal')
    plt.title("Speaker Classification for Text Transcript Based Classifier")
    plt.show()
    print("\n")
    print(f"Description:")
    print("if predicted is teacher and actual is teacher then actual is teacher then it is a true positive")
    print("if predicted is teacher but actual is student then it is a false negative")
    print("if predicted is student but actual is student then it is a true negative")
    print("if predicted is student but actual is teacher then it is a false positive")


def verify_confusion_matrix_datastructure(truth,prediction):
    #matrix of shape (2,2)
    matrix = np.zeros((2,2))
    if len(prediction) != len(truth):
        print(f"Length mismatch between Original and Prediction: Original Length= {len(truth)}, Prediction Length = {len(prediction)}")
        sys.exit(1) 
    for index in range(len(truth)):
        if truth[index] == 1:
            if prediction[index] == 1:
                matrix[1,1] += 1
            else:
                matrix[1,0] += 1
        else:
            if prediction[index] == 1:
                matrix[0,1] += 1
            else:
                matrix[0,0] += 1
    print(f"{matrix[0]}\n{matrix[1]}")
        
def statistics(truth,numerical_guess):
    report = classification_report(truth,numerical_guess)
    precision = precision_score(truth, numerical_guess)
    recall = recall_score(truth, numerical_guess)
    f1 = f1_score(truth, numerical_guess)
    return {"performance":report,"precision":precision,"recall":recall, "f1":f1}



if "__name__" == "__main__":
    #initiate 2 arrays of equal length where there is more true positives  ---> using a for loops, load in these values
    true = [1,1,1,1,1,1,1,0,0,0,0,0,0,0]
    predictions = np.ones(14) 
    for i in range(10,14):
        predictions[i] = 0
    print(f"True: {true} \n Predictions:{predictions}")    
    blue_colored_display_performance(true,predictions)     #call the display functions
    vridis_colored_display_performace(true,predictions) #call the display functions
    verify_confusion_matrix_datastructure(true,predictions)  #call the matrix verification function
    print(statistics(true,predictions)) #visually and mathematically compare the 2 results



    #initiate 2 arrays of equal length where there are more true negatives  ---> using a for loops, load in these values
    predictions = np.zeros(14)
    for i in range(4):
        predictions[i] = 1
    print(f"True: {true} \n Predictions:{predictions}")
    blue_colored_display_performance(true,predictions)
    vridis_colored_display_performace(true,predictions)
    verify_confusion_matrix_datastructure(true,predictions)
    print(statistics(true,predictions))


    #initiate 2 arrays of equal length where there are more false negatives  ---> using a for loops, load in these values
    predictions = [0,0,0,0,0,1,1,1,1,1,0,0,0,0]
    print(f"True: {true} \n Predictions:{predictions}")
    blue_colored_display_performance(true,predictions)
    vridis_colored_display_performace(true,predictions)
    verify_confusion_matrix_datastructure(true,predictions)
    print(statistics(true,predictions))    


    #initiate 2 arrays of equal length where there are more false positives  ---> using a for loops, load in these values
    predictions = [1,1,1,1,1,0,0,0,0,0,1,1,1,1]
    print(f"True: {true} \n Predictions:{predictions}")
    blue_colored_display_performance(true,predictions)
    vridis_colored_display_performace(true,predictions)
    verify_confusion_matrix_datastructure(true,predictions)
    print(statistics(true,predictions))    