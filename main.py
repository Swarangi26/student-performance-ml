import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

data = pd.read_csv("dataset.csv")
print("First 5 rows of datase:")
print(data.head())

X = data[['study_hours','attendance','previous_score','assignments_score']]
y = data['final_score']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

model = LinearRegression()

model.fit(X_train,y_train)

predictions = model.predict(X_test)

score = r2_score(y_test,predictions)

print("\nModel Accuracy (R2 Score):",score)

plt.scatter(y_test,predictions)
plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Actual vs Predicted Marks")
plt.show()