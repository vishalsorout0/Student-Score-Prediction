from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


data=pd.read_csv('Students Performance Dataset.csv')

# sorting the data so that we can get a specific pattern in histogram
data['Study_Hours_per_Week']=sorted(data['Study_Hours_per_Week'])
data['Final_Score']=sorted(data['Final_Score'])
data['Attendance (%)']=sorted(data['Attendance (%)'])
data['Sleep_Hours_per_Night']=sorted(data['Sleep_Hours_per_Night'])
data['Stress_Level (1-10)']=sorted(data['Stress_Level (1-10)'],reverse=True)


X=data[['Study_Hours_per_Week','Attendance (%)','Sleep_Hours_per_Night','Stress_Level (1-10)']]
y=data['Final_Score']

model=LinearRegression()
model.fit(X,y)
predicted=model.predict(X)

mse=mean_squared_error(y,predicted)
rmse=np.sqrt(mse)
mae=mean_absolute_error(y,predicted)
r2=r2_score(y,predicted)

print("mse=",round(mse,2))
print("rmse=",round(rmse,2))
print("mae=",round(mae,2))
print("r2_score(model accuracy)=",round(r2,4))#1=best,0=average,<0=worst

# histogram
plt.figure(figsize=(10,6))#10 is width and 6 is height
plt.hist(data['Final_Score'],bins=60,color='skyblue',edgecolor='black')
plt.title("distribution of FINAL EXAM SCORE:")
plt.xlabel("final exam score")
plt.ylabel("no. of students")
plt.grid(True)
plt.legend()
plt.show()



# scatter+regression line
plt.figure(figsize=(10,6))#10 is width and 6 is height
plt.scatter(X['Study_Hours_per_Week'],y,color='blue',label='Actual Score')
plt.plot(X['Study_Hours_per_Week'],predicted,color="red",label="Predicted Scores (regression line)")
plt.title("model prediction v/s actual score")
plt.xlabel("study hours per week")
plt.ylabel("final output")
plt.grid(True)
plt.legend()
plt.show()


# to test
hours=float(input("tell the number of hours you studied in a week:"))
attendence=float(input("give the attendence percentage:"))
sleeptime=float(input("give the time you sleep everyday:"))
stresslevel=float(input("give your stress level between 1-10:"))



predicted_new_score=model.predict([[hours,attendence,sleeptime,stresslevel]])
print(f" your score will be nearly {predicted_new_score}")


