import pandas as pd
import numpy as np

print(np.random.seed(42))
hours = np.linspace(0,10,20)
print(hours)
score = 5 + 8*hours + np.random.normal(0,3,size=len(hours))

df = pd.DataFrame({
    "study_hours": hours,
    "score": score
})
print(df)

df.to_csv("../data/study_scores.csv", index = False)
print("\nGespeichter unter: data/study_scores.csv")