from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, precision_recall_fscore_support
import numpy as np
import matplotlib.pyplot as plt


def display_matrix(true,pred):
    plt.figure(figsize=(4,3))
    print("Visualization Begins")
    cm = confusion_matrix(true, pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Teacher","Student"])
    disp.plot(cmap='Blues',xticks_rotation='horizontal')
    plt.title("Confusion Matrix for Speaker Classification")
    plt.show()
    print(f"Description:")
    print("if predicted is teacher and actual is teacher then actual is teacher then it is a true positive")
    print("if predicted is teacher but actual is student then it is a false negative")
    print("if predicted is student but actual is student then it is a true negative")
    print("if predicted is student but actual is teacher then it is a false positive")
    tn, fp, fn, tp = confusion_matrix(true,pred).ravel()
    # Print the results
    print(f"\nTrue Negatives (TN): {tn}")
    print(f"False Positives (FP): {fp}")
    print(f"False Negatives (FN): {fn}")
    print(f"True Positives (TP): {tp}")
    print(classification_report(true,pred))