import pandas as pd 
import numpy as np 
from pathlib import Path 

from sklearn .preprocessing import StandardScaler 
from sklearn .model_selection import train_test_split 



data_path =(
Path (__file__ ).resolve ().parent 
/"data"
/"Food_Delivery_Time_Prediction.csv"
)

if not data_path .exists ():
    raise FileNotFoundError (
    f"Dataset not found: {data_path}. "
    "Place Food_Delivery_Time_Prediction.csv in the data folder."
    )

df =pd .read_csv (data_path )


print ("Dataset Shape:",df .shape )


print ("Column Names:",df .columns )


df .info ()

print ("Missing Values:")
print (df .isnull ().sum ())

print ("\nTotal Missing Values:")
print (df .isnull ().sum ().sum ())

print ("Duplicate Rows:",df .duplicated ().sum ())

df =df .drop_duplicates ().copy ()

print ("Dataset Shape:",df .shape )


df .columns =df .columns .str .strip ()


df =df .replace (r'^\s*$',np .nan ,regex =True )


text_columns =df .select_dtypes (include =["object","string"]).columns 
for col in text_columns :
    df [col ]=df [col ].str .strip ()

if "Delivery_Time"not in df .columns :
    raise KeyError ("Missing required target column: Delivery_Time")

df ["Delivery_Time"]=pd .to_numeric (df ["Delivery_Time"],errors ="coerce")
df .loc [df ["Delivery_Time"]<=0 ,"Delivery_Time"]=np .nan 
df =df .dropna (subset =["Delivery_Time"]).copy ()



location_columns =["Customer_Location","Restaurant_Location"]
missing_locations =[col for col in location_columns if col not in df .columns ]
if missing_locations :
    raise KeyError (f"Missing required location columns: {missing_locations}")

for col in location_columns :
    coordinates =df [col ].astype ("string").str .extract (
    r"^\s*\(\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)\s*$"
    )
    coordinates =coordinates .apply (pd .to_numeric ,errors ="coerce")
    if coordinates .isna ().all ().any ():
        raise ValueError (f"Could not parse any coordinates in {col}")
    df [f"{col}_Latitude"]=coordinates [0 ]
    df [f"{col}_Longitude"]=coordinates [1 ]

df =df .drop (columns =location_columns )
print (df .isnull ().sum ())


X =df .drop (columns =["Delivery_Time","Order_ID"],errors ="ignore")
y =df ["Delivery_Time"]

X_train ,X_test ,y_train ,y_test =train_test_split (
X ,y ,
test_size =0.2 ,
random_state =42 
)

numeric_cols =X_train .select_dtypes (include =[np .number ]).columns .tolist ()
categorical_cols =X_train .select_dtypes (
include =["object","string","category"]
).columns .tolist ()

for col in numeric_cols :
    median_value =X_train [col ].median ()
    if pd .isna (median_value ):
        median_value =0 

    X_train [col ]=X_train [col ].fillna (median_value )
    X_test [col ]=X_test [col ].fillna (median_value )

for col in categorical_cols :
    modes =X_train [col ].mode ()
    if modes .empty :
        X_train [col ]=X_train [col ].fillna ("Unknown")
        X_test [col ]=X_test [col ].fillna ("Unknown")
    else :
        mode_value =modes .iloc [0 ]
        X_train [col ]=X_train [col ].fillna (mode_value )
        X_test [col ]=X_test [col ].fillna (mode_value )

X_train =pd .get_dummies (
X_train ,
columns =categorical_cols ,
dtype =int 
)

X_test =pd .get_dummies (
X_test ,
columns =categorical_cols ,
dtype =int 
)

X_test =X_test .reindex (
columns =X_train .columns ,
fill_value =0 
)

scaler =StandardScaler ()

X_train [numeric_cols ]=scaler .fit_transform (
X_train [numeric_cols ]
)

X_test [numeric_cols ]=scaler .transform (
X_test [numeric_cols ]
)

target_scaler =StandardScaler ()

y_train_scaled =target_scaler .fit_transform (
y_train .to_frame ()
).ravel ()

y_test_scaled =target_scaler .transform (
y_test .to_frame ()
).ravel ()

print (y_train_scaled [:10 ])


print ("Training Dataset Shape:",X_train .shape )

print ("Testing Dataset Shape:",X_test .shape )

print ("\nRemaining Missing Values:")
print (X_train .isnull ().sum ())

print ("\nProcessed Dataset:")
print (X_train .head ())