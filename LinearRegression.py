




import pandas as pd 
import numpy as np 
import matplotlib .pyplot as plt 
import seaborn as sns 
from IPython .display import display 

from Exploratory import df_clean 

from sklearn .model_selection import train_test_split 
from sklearn .linear_model import LinearRegression 
from sklearn .preprocessing import StandardScaler 
from sklearn .preprocessing import OneHotEncoder 
from sklearn .compose import ColumnTransformer 
from sklearn .pipeline import Pipeline 
from sklearn .impute import SimpleImputer 

from sklearn .metrics import (
mean_squared_error ,
mean_absolute_error ,
r2_score 
)






features =[
"Distance",
"Traffic_Conditions",
"Weather_Conditions",
"Order_Priority",
"Vehicle_Type",
"Order_Cost",
"Delivery_Person_Experience",
"Order_Hour",
"Rush_Hour"
]


available_features =[
col for col in features if col in df_clean .columns 
]

print ("Selected Features:")
print (available_features )


X =df_clean [available_features ].copy ()


y =df_clean ["Delivery_Time"]






X_train ,X_test ,y_train ,y_test =train_test_split (
X ,
y ,
test_size =0.2 ,
random_state =42 
)

print ("\nTraining Data Shape:",X_train .shape )
print ("Testing Data Shape:",X_test .shape )







numerical_columns =X .select_dtypes (
include ="number"
).columns .tolist ()


categorical_columns =X .select_dtypes (
exclude ="number"
).columns .tolist ()


numerical_pipeline =Pipeline ([
("imputer",SimpleImputer (strategy ="median")),
("scaler",StandardScaler ())
])


categorical_pipeline =Pipeline ([
("imputer",SimpleImputer (strategy ="most_frequent")),
("encoder",OneHotEncoder (handle_unknown ="ignore"))
])


preprocessor =ColumnTransformer ([
("numerical",numerical_pipeline ,numerical_columns ),
("categorical",categorical_pipeline ,categorical_columns )
])


X_train_processed =preprocessor .fit_transform (X_train )

X_test_processed =preprocessor .transform (X_test )







linear_model =LinearRegression ()


linear_model .fit (X_train_processed ,y_train )

print ("\nLinear Regression Model Trained Successfully")






y_pred =linear_model .predict (X_test_processed )


linear_results =pd .DataFrame ({
"Actual Delivery Time":y_test ,
"Predicted Delivery Time":y_pred 
})

print ("\nActual vs Predicted Delivery Time")

display (linear_results .head (10 ).round (2 ))







mse =mean_squared_error (y_test ,y_pred )


r2 =r2_score (y_test ,y_pred )


mae =mean_absolute_error (y_test ,y_pred )

print ("\nLinear Regression Evaluation")
print ("--------------------------------")

print ("Mean Squared Error (MSE):",round (mse ,4 ))

print ("R-Squared Score (R²):",round (r2 ,4 ))

print ("Mean Absolute Error (MAE):",round (mae ,4 ))






plt .figure (figsize =(8 ,6 ))

plt .scatter (
y_test ,
y_pred ,
color ="blue",
alpha =0.6 
)


plt .plot (
[y_test .min (),y_test .max ()],
[y_test .min (),y_test .max ()],
color ="red",
linestyle ="--",
linewidth =2 
)

plt .xlabel ("Actual Delivery Time (Minutes)")
plt .ylabel ("Predicted Delivery Time (Minutes)")
plt .title ("Linear Regression: Actual vs Predicted")

plt .grid (True ,alpha =0.3 )

plt .show ()

print ("\nLinear Regression Completed Successfully")