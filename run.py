"""Run EVERYTHING with no arguments:  python run.py
(dataset -> encoder fine-tuning -> concat+MLP -> cross/dual-head/multi-head attention -> ablation -> summary)
See scripts/run_all.py --help for optional switches."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
from run_all import main

if __name__ == "__main__":
    main()
