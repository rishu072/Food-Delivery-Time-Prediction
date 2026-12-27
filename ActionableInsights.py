



from ModelEvaluation import (
X_test ,
y_test ,
y_pred ,
y_class_pred ,
y_probability ,
y_test_class ,
)

import pandas as pd 
import matplotlib .pyplot as plt 
import seaborn as sns 
from IPython .display import display 







insights =X_test .copy ()


insights ["Actual_Delivery_Time"]=y_test 


insights ["Predicted_Delivery_Time"]=y_pred 


insights ["Predicted_Status"]=y_class_pred 


insights ["Delay_Probability"]=y_probability 


insights ["Actual_Status"]=y_test_class 

print ("Prediction Dataset")

display (insights .head (10 ))






if "Distance"in insights .columns :


    insights ["Distance_Category"]=pd .cut (
    insights ["Distance"],
    bins =[0 ,5 ,10 ,15 ,float ("inf")],
    labels =[
    "0-5 KM",
    "5-10 KM",
    "10-15 KM",
    "Above 15 KM"
    ],
    include_lowest =True 
    )

    distance_analysis =insights .groupby (
    "Distance_Category",
    observed =True 
    ).agg (
    Total_Orders =("Actual_Status","size"),
    Average_Predicted_Time =("Predicted_Delivery_Time","mean"),
    Delay_Probability =("Delay_Probability","mean"),
    Actual_Delay_Rate =("Actual_Status","mean")
    )

    print ("\nDistance Based Analysis")

    display (distance_analysis .round (3 ))


    plt .figure (figsize =(9 ,5 ))

    distance_analysis ["Average_Predicted_Time"].plot (
    kind ="bar",
    color ="skyblue",
    edgecolor ="black"
    )

    plt .title ("Distance vs Predicted Delivery Time")
    plt .xlabel ("Distance Category")
    plt .ylabel ("Average Predicted Time (Minutes)")
    plt .xticks (rotation =0 )
    plt .tight_layout ()
    plt .show ()

    print ("Recommendation:")
    print ("Review routes with high predicted delivery times.")
    print ("Test shorter routes and nearby delivery assignments.")






if "Traffic_Conditions"in insights .columns :

    traffic_analysis =insights .groupby (
    "Traffic_Conditions"
    ).agg (
    Total_Orders =("Actual_Status","size"),
    Average_Predicted_Time =("Predicted_Delivery_Time","mean"),
    Delay_Probability =("Delay_Probability","mean"),
    Actual_Delay_Rate =("Actual_Status","mean")
    )

    print ("\nTraffic Conditions Analysis")

    display (traffic_analysis .round (3 ))


    plt .figure (figsize =(8 ,5 ))

    traffic_analysis ["Delay_Probability"].plot (
    kind ="bar",
    color ="orange",
    edgecolor ="black"
    )

    plt .title ("Traffic Conditions vs Delay Probability")
    plt .xlabel ("Traffic Conditions")
    plt .ylabel ("Average Delay Probability")
    plt .ylim (0 ,1 )
    plt .xticks (rotation =0 )
    plt .tight_layout ()
    plt .show ()

    print ("Recommendation:")
    print ("Test additional delivery staffing during high-risk periods.")






if "Rush_Hour"in insights .columns :

    rush_hour_analysis =insights .groupby (
    "Rush_Hour"
    ).agg (
    Total_Orders =("Actual_Status","size"),
    Average_Predicted_Time =("Predicted_Delivery_Time","mean"),
    Delay_Probability =("Delay_Probability","mean"),
    Actual_Delay_Rate =("Actual_Status","mean")
    )

    rush_hour_analysis =rush_hour_analysis .rename (
    index ={
    0 :"Non-Rush Hour",
    1 :"Rush Hour"
    }
    )

    print ("\nRush Hour Analysis")

    display (rush_hour_analysis .round (3 ))


    plt .figure (figsize =(8 ,5 ))

    rush_hour_analysis ["Average_Predicted_Time"].plot (
    kind ="bar",
    color ="lightgreen",
    edgecolor ="black"
    )

    plt .title ("Rush Hour vs Predicted Delivery Time")
    plt .xlabel ("Time Category")
    plt .ylabel ("Average Predicted Time (Minutes)")
    plt .xticks (rotation =0 )
    plt .tight_layout ()
    plt .show ()

    print ("Recommendation:")
    print ("Review staffing requirements during lunch and dinner hours.")






if "Delivery_Person_Experience"in insights .columns :

    experience_analysis =insights .groupby (
    "Delivery_Person_Experience"
    ).agg (
    Total_Orders =("Actual_Status","size"),
    Average_Predicted_Time =("Predicted_Delivery_Time","mean"),
    Delay_Probability =("Delay_Probability","mean"),
    Actual_Delay_Rate =("Actual_Status","mean")
    )

    print ("\nDelivery Person Experience Analysis")

    display (experience_analysis .round (3 ))


    plt .figure (figsize =(10 ,5 ))

    experience_analysis ["Average_Predicted_Time"].plot (
    kind ="bar",
    color ="salmon",
    edgecolor ="black"
    )

    plt .title ("Delivery Experience vs Predicted Delivery Time")
    plt .xlabel ("Delivery Person Experience")
    plt .ylabel ("Average Predicted Time (Minutes)")
    plt .xticks (rotation =45 )
    plt .tight_layout ()
    plt .show ()

    print ("Recommendation:")
    print ("Provide navigation and time management training.")
    print ("Test mentoring programs for less experienced staff.")

else :

    print ("\nDelivery experience column is unavailable.")
    print ("Experience-based training analysis cannot be verified.")






print ("\nOverall Delivery Insights")
print ("--------------------------------")

print ("Total Test Orders:",len (insights ))

print (
"Average Actual Delivery Time:",
round (insights ["Actual_Delivery_Time"].mean (),2 ),
"Minutes"
)

print (
"Average Predicted Delivery Time:",
round (insights ["Predicted_Delivery_Time"].mean (),2 ),
"Minutes"
)

print (
"Predicted Fast Deliveries:",
(insights ["Predicted_Status"]==0 ).sum ()
)

print (
"Predicted Delayed Deliveries:",
(insights ["Predicted_Status"]==1 ).sum ()
)

print (
"Predicted Delay Percentage:",
round (insights ["Predicted_Status"].mean ()*100 ,2 ),
"%"
)

print (
"Actual Delay Percentage:",
round (insights ["Actual_Status"].mean ()*100 ,2 ),
"%"
)






delivery_counts =insights ["Predicted_Status"].value_counts ()

delivery_counts =delivery_counts .reindex (
[0 ,1 ],
fill_value =0 
)

plt .figure (figsize =(7 ,6 ))

plt .pie (
delivery_counts ,
labels =["Fast","Delayed"],
autopct ="%1.1f%%",
colors =["lightgreen","salmon"],
startangle =90 
)

plt .title ("Predicted Delivery Status Distribution")

plt .show ()

print ("\nActionable Insights Completed Successfully")