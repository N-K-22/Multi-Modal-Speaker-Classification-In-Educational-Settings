from enum import Enum


class ModelStatus(Enum):
    TRAIN = "train"
    EVALUATE = "evaluate"



if __name__ == "__main__":
    print(f" Train Enum: {ModelStatus.TRAIN}")
    print(f"Evaluate Enum: {ModelStatus.EVALUATE}")
    