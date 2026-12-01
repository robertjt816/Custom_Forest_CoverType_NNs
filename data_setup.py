import numpy as np
import pandas as pd

rng = np.random.default_rng(39403947)

def dataset_setup(csv_path):   
    raw_df = pd.read_csv(csv_path)

    #Randomly select the 5 classes to keep
    
    chosen_classes = rng.choice(7, size=5, replace=False)
    chosen_classes = chosen_classes + 1
    raw_df = raw_df[raw_df["Cover_Type"].isin(chosen_classes)]

    #Create new df only containing 2500 samples of the each of the chosen_classes
    cov_type_df = pd.DataFrame()
    for i in chosen_classes:
        same_class_df = raw_df[raw_df["Cover_Type"] == i]
        rng_sample = same_class_df.sample(n=2500, random_state=rng)
        cov_type_df = pd.concat([cov_type_df, rng_sample])

    #Splits dfs into inputs (x) and ground truths (y)
    x = cov_type_df.drop(columns=["Cover_Type"])
    y = cov_type_df["Cover_Type"]

    return x, y

#Fitting 1d ground truth list to the 5 node output of the baseline MLP
# +Converts ground truth list to values 0-4 instead of random 5 from 1-7
def y_shaping(y, classes, n_outputs):
    adjusted_indices = np.searchsorted(classes, y) #Converts y's gt classes to 0-4 instead of random 5 from 1-7
    gt = np.zeros((len(y), n_outputs))
    row_indices = np.arange(len(y)) #Creates a list from 0 to y
    gt[row_indices, adjusted_indices] = 1
    return gt, adjusted_indices #First return val: formatted for MLP, Second return val: formatted for accuracy measure