
import sys, os
from pathlib import Path
# https://www.kaggle.com/competitions/playground-series-s6e4/overview
NOTEBOOK_DIR = Path.cwd()
PROJECT_ROOT = NOTEBOOK_DIR.parent
TRAIN_DATA = PROJECT_ROOT / "data" / "train.csv"
TEST_DATA = PROJECT_ROOT / "data" / "test.csv"
SUBMISSION_DATA = PROJECT_ROOT / "submissions" / "submission.csv"
SUBMISSION_SAMPLE = PROJECT_ROOT / "data" / "sample_submission.csv"

import pandas as pd, numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
from IPython.display import display, clear_output