



from LogisticRegression import (
X_test ,
y_test ,
y_pred ,
y_test_class ,
y_class_pred ,
y_probability ,
threshold ,
)

import pandas as pd 
import numpy as np 
import matplotlib .pyplot as plt 
import seaborn as sns 
from IPython .display import display 

from sklearn .metrics import (
mean_squared_error ,
mean_absolute_error ,
r2_score ,
accuracy_score ,
precision_score ,
recall_score ,
f1_score ,
confusion_matrix ,
roc_curve ,
auc 
)






mse =mean_squared_error (y_test ,y_pred )

mae =mean_absolute_error (y_test ,y_pred )

r2 =r2_score (y_test ,y_pred )

print ("Linear Regression Performance")
print ("--------------------------------")

print ("Mean Squared Error:",round (mse ,4 ))
print ("Mean Absolute Error:",round (mae ,4 ))
print ("R-Squared Score:",round (r2 ,4 ))






accuracy =accuracy_score (y_test_class ,y_class_pred )

precision =precision_score (
y_test_class ,y_class_pred ,zero_division =0 
)

recall =recall_score (
y_test_class ,y_class_pred ,zero_division =0 
)

f1 =f1_score (
y_test_class ,y_class_pred ,zero_division =0 
)

print ("\nLogistic Regression Performance")
print ("--------------------------------")

print ("Accuracy:",round (accuracy ,4 ))
print ("Precision:",round (precision ,4 ))
print ("Recall:",round (recall ,4 ))
print ("F1 Score:",round (f1 ,4 ))






model_comparison =pd .DataFrame ({

"Model":[
"Linear Regression",
"Linear Regression",
"Linear Regression",
"Logistic Regression",
"Logistic Regression",
"Logistic Regression",
"Logistic Regression"
],

"Evaluation Metric":[
"MSE",
"MAE",
"R-Squared",
"Accuracy",
"Precision",
"Recall",
"F1 Score"
],

"Score":[
mse ,
mae ,
r2 ,
accuracy ,
precision ,
recall ,
f1 
]
})

print ("\nModel Performance Comparison")

display (model_comparison .round (4 ))









linear_class_pred =(y_pred >threshold ).astype (int )

comparison =pd .DataFrame ({

"Model":[
"Linear Regression",
"Logistic Regression"
],

"Accuracy":[
accuracy_score (y_test_class ,linear_class_pred ),
accuracy 
],

"Precision":[
precision_score (
y_test_class ,linear_class_pred ,
zero_division =0 
),
precision 
],

"Recall":[
recall_score (
y_test_class ,linear_class_pred ,
zero_division =0 
),
recall 
],

"F1 Score":[
f1_score (
y_test_class ,linear_class_pred ,
zero_division =0 
),
f1 
]
})

print ("\nDelivery Status Prediction Comparison")

display (comparison .round (4 ))






comparison .set_index ("Model").plot (
kind ="bar",
figsize =(10 ,6 ),
color =["skyblue","orange","green","red"]
)

plt .title ("Model Performance Comparison")
plt .xlabel ("Machine Learning Models")
plt .ylabel ("Score")
plt .ylim (0 ,1.1 )
plt .xticks (rotation =0 )
plt .legend ()
plt .grid (axis ="y",alpha =0.3 )
plt .tight_layout ()
plt .show ()







linear_cm =confusion_matrix (
y_test_class ,
linear_class_pred ,
labels =[0 ,1 ]
)


logistic_cm =confusion_matrix (
y_test_class ,
y_class_pred ,
labels =[0 ,1 ]
)



fig ,axes =plt .subplots (1 ,2 ,figsize =(13 ,5 ))


sns .heatmap (
linear_cm ,
annot =True ,
fmt ="d",
cmap ="Blues",
xticklabels =["Fast","Delayed"],
yticklabels =["Fast","Delayed"],
ax =axes [0 ]
)

axes [0 ].set_title ("Linear Regression Confusion Matrix")
axes [0 ].set_xlabel ("Predicted Status")
axes [0 ].set_ylabel ("Actual Status")



sns .heatmap (
logistic_cm ,
annot =True ,
fmt ="d",
cmap ="Greens",
xticklabels =["Fast","Delayed"],
yticklabels =["Fast","Delayed"],
ax =axes [1 ]
)

axes [1 ].set_title ("Logistic Regression Confusion Matrix")
axes [1 ].set_xlabel ("Predicted Status")
axes [1 ].set_ylabel ("Actual Status")

plt .tight_layout ()
plt .show ()






if y_test_class .nunique ()==2 :


    fpr_linear ,tpr_linear ,_ =roc_curve (
    y_test_class ,
    y_pred 
    )

    auc_linear =auc (fpr_linear ,tpr_linear )


    fpr_logistic ,tpr_logistic ,_ =roc_curve (
    y_test_class ,
    y_probability 
    )

    auc_logistic =auc (fpr_logistic ,tpr_logistic )


    plt .figure (figsize =(9 ,6 ))

    plt .plot (
    fpr_linear ,
    tpr_linear ,
    color ="blue",
    linewidth =2 ,
    label =f"Linear Regression (AUC = {auc_linear:.3f})"
    )

    plt .plot (
    fpr_logistic ,
    tpr_logistic ,
    color ="green",
    linewidth =2 ,
    label =f"Logistic Regression (AUC = {auc_logistic:.3f})"
    )


    plt .plot (
    [0 ,1 ],
    [0 ,1 ],
    color ="red",
    linestyle ="--",
    label ="Random Prediction"
    )

    plt .xlabel ("False Positive Rate")
    plt .ylabel ("True Positive Rate")
    plt .title ("ROC Curve Comparison")
    plt .legend (loc ="lower right")
    plt .grid (alpha =0.3 )
    plt .show ()

    print ("Linear Regression AUC:",round (auc_linear ,4 ))
    print ("Logistic Regression AUC:",round (auc_logistic ,4 ))

else :

    print ("ROC requires both Fast and Delayed test examples.")


print ("\nModel Evaluation Completed Successfully")