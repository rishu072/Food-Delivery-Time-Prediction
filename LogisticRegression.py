



from LinearRegression import (
df_clean ,
X_test ,
X_train_processed ,
X_test_processed ,
y_train ,
y_test ,
y_pred ,
)


import pandas as pd 
import matplotlib .pyplot as plt 
import seaborn as sns 
from IPython .display import display 
from sklearn .linear_model import LogisticRegression 

from sklearn .metrics import (
accuracy_score ,
precision_score ,
recall_score ,
f1_score ,
confusion_matrix ,
classification_report 
)







threshold =40 


df_clean ["Delivery_Status"]=(
df_clean ["Delivery_Time"]>threshold 
).astype (int )


print ("Delivery Status Classification")

display (df_clean [[
"Delivery_Time",
"Delivery_Status"
]].head (10 ))



print ("\nDelivery Status Distribution")

print (df_clean ["Delivery_Status"].value_counts ())

print ("\n0 = Fast Delivery")
print ("1 = Delayed Delivery")







y_train_class =(y_train >threshold ).astype (int )

y_test_class =(y_test >threshold ).astype (int )

print ("\nTraining Target Shape:",y_train_class .shape )

print ("Testing Target Shape:",y_test_class .shape )


if y_train_class .nunique ()<2 :
    raise ValueError (
    "Training data needs both Fast and Delayed deliveries. "
    "Check the delivery time threshold."
    )







logistic_model =LogisticRegression (
max_iter =1000 ,
random_state =42 
)


logistic_model .fit (
X_train_processed ,
y_train_class 
)

print ("\nLogistic Regression Model Trained Successfully")






y_class_pred =logistic_model .predict (
X_test_processed 
)


y_probability =logistic_model .predict_proba (
X_test_processed 
)[:,1 ]



logistic_results =pd .DataFrame ({
"Actual Status":y_test_class ,
"Predicted Status":y_class_pred ,
"Delay Probability":y_probability 
})


logistic_results ["Actual Status"]=(
logistic_results ["Actual Status"].map ({
0 :"Fast",
1 :"Delayed"
})
)

logistic_results ["Predicted Status"]=(
logistic_results ["Predicted Status"].map ({
0 :"Fast",
1 :"Delayed"
})
)

print ("\nActual vs Predicted Delivery Status")

display (logistic_results .head (10 ).round (3 ))







accuracy =accuracy_score (
y_test_class ,
y_class_pred 
)


precision =precision_score (
y_test_class ,
y_class_pred ,
zero_division =0 
)


recall =recall_score (
y_test_class ,
y_class_pred ,
zero_division =0 
)


f1 =f1_score (
y_test_class ,
y_class_pred ,
zero_division =0 
)

print ("\nLogistic Regression Evaluation")
print ("--------------------------------")

print ("Accuracy:",round (accuracy ,4 ))

print ("Precision:",round (precision ,4 ))

print ("Recall:",round (recall ,4 ))

print ("F1 Score:",round (f1 ,4 ))

print ("Accuracy Percentage:",round (accuracy *100 ,2 ),"%")






print ("\nClassification Report")

print (classification_report (
y_test_class ,
y_class_pred ,
labels =[0 ,1 ],
target_names =["Fast","Delayed"],
zero_division =0 
))






cm =confusion_matrix (
y_test_class ,
y_class_pred ,
labels =[0 ,1 ]
)

print ("\nConfusion Matrix")

print (cm )






plt .figure (figsize =(7 ,5 ))

sns .heatmap (
cm ,
annot =True ,
fmt ="d",
cmap ="Blues",
xticklabels =["Fast","Delayed"],
yticklabels =["Fast","Delayed"]
)

plt .title ("Logistic Regression Confusion Matrix")

plt .xlabel ("Predicted Delivery Status")

plt .ylabel ("Actual Delivery Status")

plt .tight_layout ()

plt .show ()

print ("\nLogistic Regression Completed Successfully")