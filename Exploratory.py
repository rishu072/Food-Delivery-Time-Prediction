import pandas as pd 
import matplotlib .pyplot as plt 
import seaborn as sns 
from IPython .display import display 

from Dataimproting import X_train 
from Feature import df_clean as df 



numerical_data =df .select_dtypes (include ="number")


print ("Basic Descriptive Statistics")
display (numerical_data .describe ())



statistics =pd .DataFrame ({
"Mean":numerical_data .mean (),
"Median":numerical_data .median (),
"Mode":numerical_data .mode ().iloc [0 ],
"Variance":numerical_data .var ()
})

print ("Descriptive Statistics")
display (statistics .round (2 ))



correlation_matrix =numerical_data .corr ()

print ("Correlation Matrix")
display (correlation_matrix )



plt .figure (figsize =(12 ,8 ))

sns .heatmap (
correlation_matrix ,
annot =True ,
cmap ="coolwarm",
fmt =".2f",
linewidths =0.5 ,
vmin =-1 ,
vmax =1 
)

plt .title ("Correlation Heatmap")
plt .tight_layout ()
plt .show ()



target_correlation =correlation_matrix ["Delivery_Time"]

target_correlation =target_correlation .drop ("Delivery_Time")

target_correlation =target_correlation .dropna ()

target_correlation =target_correlation .sort_values (
key =abs ,
ascending =False 
)

print ("Correlation with Delivery Time")
print (target_correlation )



plt .figure (figsize =(10 ,5 ))

target_correlation .plot (
kind ="bar",
color ="skyblue",
edgecolor ="black"
)

plt .title ("Feature Correlation with Delivery Time")
plt .xlabel ("Features")
plt .ylabel ("Correlation Value")
plt .axhline (y =0 ,color ="black")
plt .xticks (rotation =45 )
plt .tight_layout ()
plt .show ()



plt .figure (figsize =(8 ,5 ))

sns .scatterplot (
data =df ,
x ="Distance",
y ="Delivery_Time"
)

plt .title ("Distance vs Delivery Time")
plt .xlabel ("Distance (KM)")
plt .ylabel ("Delivery Time (Minutes)")
plt .show ()



sns .pairplot (
df [["Distance","Delivery_Time","Order_Cost"]]
)

plt .show ()



numerical_columns =[
"Distance",
"Delivery_Time",
"Order_Cost"
]



for col in numerical_columns :

    plt .figure (figsize =(8 ,4 ))

    sns .boxplot (
    x =df [col ],
    color ="skyblue"
    )

    plt .title (f"Boxplot of {col}")
    plt .xlabel (col )
    plt .show ()



for col in numerical_columns :

    Q1 =df [col ].quantile (0.25 )

    Q3 =df [col ].quantile (0.75 )

    IQR =Q3 -Q1 

    lower_bound =float (Q1 -1.5 *IQR )

    upper_bound =float (Q3 +1.5 *IQR )

    outliers =df [
    (df [col ]<lower_bound )|
    (df [col ]>upper_bound )
    ]

    print ("Column Name:",col )
    print ("First Quartile:",Q1 )
    print ("Third Quartile:",Q3 )
    print ("IQR:",IQR )
    print ("Lower Bound:",lower_bound )
    print ("Upper Bound:",upper_bound )
    print ("Total Outliers:",len (outliers ))
    print ("--------------------------------")



df_clean =df .copy ()


columns_to_handle =[
"Distance",
"Order_Cost"
]


for col in columns_to_handle :

    Q1 =df_clean .loc [X_train .index ,col ].quantile (0.25 )

    Q3 =df_clean .loc [X_train .index ,col ].quantile (0.75 )

    IQR =Q3 -Q1 

    lower_bound =float (Q1 -1.5 *IQR )

    upper_bound =float (Q3 +1.5 *IQR )

    if IQR >0 :

        df_clean [col ]=df_clean [col ].clip (
        lower =lower_bound ,
        upper =upper_bound 
        )

print ("Outlier Handling Completed Successfully")


for col in columns_to_handle :

    fig ,axes =plt .subplots (1 ,2 ,figsize =(12 ,4 ))


    sns .boxplot (
    x =df [col ],
    ax =axes [0 ],
    color ="salmon"
    )

    axes [0 ].set_title (f"Before Handling - {col}")



    sns .boxplot (
    x =df_clean [col ],
    ax =axes [1 ],
    color ="lightgreen"
    )

    axes [1 ].set_title (f"After Handling - {col}")

    plt .tight_layout ()
    plt .show ()


print ("Original Dataset Shape:",df .shape )

print ("Cleaned Dataset Shape:",df_clean .shape )

print ("\nUpdated Descriptive Statistics:")

display (df_clean .describe ())

print ("\nCleaned Dataset:")

display (df_clean .head ())

print ("\nEDA Completed Successfully")