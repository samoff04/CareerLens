import pandas as pd

def load_data():
    df = pd.read_csv("data/jobs.csv")
    df.dropna(inplace=True)
    return df