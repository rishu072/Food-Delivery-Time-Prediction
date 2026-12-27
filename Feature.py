import numpy as np 
from IPython .display import display 

from Dataimproting import df 

df_clean =df .copy ()



def haversine (lat1 ,lon1 ,lat2 ,lon2 ):


    R =6371 


    lat1 =np .radians (lat1 )
    lon1 =np .radians (lon1 )
    lat2 =np .radians (lat2 )
    lon2 =np .radians (lon2 )


    dlat =lat2 -lat1 
    dlon =lon2 -lon1 


    a =(
    np .sin (dlat /2 )**2 
    +np .cos (lat1 )
    *np .cos (lat2 )
    *np .sin (dlon /2 )**2 
    )

    c =2 *np .arcsin (np .sqrt (np .clip (a ,0 ,1 )))


    distance =R *c 

    return distance 



coordinate_columns =[
"Customer_Location_Latitude",
"Customer_Location_Longitude",
"Restaurant_Location_Latitude",
"Restaurant_Location_Longitude",
]
missing_coordinates =[
column for column in coordinate_columns if column not in df_clean .columns 
]
if missing_coordinates :
    raise KeyError (f"Missing coordinate columns: {missing_coordinates}")

df_clean ["Straight_Line_Distance_km"]=haversine (
df_clean ["Customer_Location_Latitude"],
df_clean ["Customer_Location_Longitude"],
df_clean ["Restaurant_Location_Latitude"],
df_clean ["Restaurant_Location_Longitude"],
)

display (df_clean [["Distance","Straight_Line_Distance_km"]].head ())




if "Order_Time"not in df_clean .columns :
    raise KeyError ("Missing required column: Order_Time")

periods =df_clean ["Order_Time"].astype ("string").str .strip ().str .casefold ()
df_clean ["Rush_Hour"]=periods .map ({
"morning":0 ,
"afternoon":1 ,
"evening":1 ,
"night":0 ,
})

print ("Rush Hour Classification")
display (df_clean [[
"Order_Time",
"Rush_Hour"
]].head (10 ))


print ("Rush Hour Distribution")

print (df_clean ["Rush_Hour"].value_counts ())



print ("\nAverage Delivery Time")

print (
df_clean .groupby ("Rush_Hour")["Delivery_Time"].mean ()
)


print ("\nDataset Shape:",df_clean .shape )

print ("\nUpdated Columns:")

print (df_clean .columns .tolist ())

print ("\nMissing Values:")

print (df_clean .isnull ().sum ())

print ("\nUpdated Dataset:")

display (df_clean .head ())

print ("\nFeature Engineering Completed Successfully")