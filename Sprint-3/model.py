# Required Imports
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle
from sklearn.metrics import mean_squared_error

# Load the dataset
df = pd.read_csv('C:/Users/amiht/OneDrive/Desktop/project/airline_passenger_satisfaction.csv')

df.isnull().sum()
updt_df = df.dropna(axis=0)
# dropping 'flight_distance' > 4100
updt_df['flight_distance'] = np.where((updt_df.flight_distance > 4100), np.nan, updt_df.flight_distance)
updt_df.dropna(subset=['flight_distance'], inplace=True)

# Dropping 'checkin_service' < 2
updt_df.loc[updt_df['checkin_service'] < 2, 'checkin_service'] = np.nan
updt_df.dropna(subset=['checkin_service'], inplace=True)

# Dropping 'departure_delay_in_minutes' > 1000
updt_df.loc[updt_df['departure_delay_in_minutes'] > 1000, 'departure_delay_in_minutes'] = np.nan
updt_df.dropna(subset=['departure_delay_in_minutes'], inplace=True)
# Creating a new dataframe for further transformations
# dropping 'arrival_delay_in_minutes' > 1000
updt_df['arrival_delay_in_minutes'] = np.where((updt_df.arrival_delay_in_minutes > 1000), np.nan, updt_df.arrival_delay_in_minutes)
updt_df.dropna(subset=['departure_delay_in_minutes'], inplace=True)

updt_df.shape

new_df = updt_df.copy()

new_df['satisfaction'] = np.where(new_df['satisfaction'] == 'satisfied', 1, 0)

new_df['Gender'] = np.where(new_df['Gender'] == 'Male', 0, 1)

new_df['type_of_travel'] = np.where(new_df['type_of_travel'] == 'Personal Travel', 0, 1)

new_df['customer_class'] = np.select(
    [
        new_df['customer_class'] == 'Eco',
        new_df['customer_class'] == 'Eco Plus',
        new_df['customer_class'] == 'Business'
    ],
    [0, 1, 2],

)

new_df['customer_type'] = np.where(new_df['customer_type'] == 'Loyal Customer', 0, 1)


new_df.drop(['Unnamed: 0','customer_type','flight_distance','departure_arrival_time_convenient','gate_location','onboard_service','checkin_service','inflight_service','cleanliness','departure_delay_in_minutes','arrival_delay_in_minutes'],axis=1, inplace=True)

X=new_df.iloc[:,:-1]
y=new_df.iloc[:,-1]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
rf_model = RandomForestClassifier(n_estimators=10, random_state=42, max_depth=10)
rf_model.fit(X_train, y_train)
y_train_pred = rf_model.predict(X_train)
y_train_pred
y_test_pred = rf_model.predict(X_test)
y_test_pred

print(accuracy_score(y_train, y_train_pred)*100)
print(accuracy_score(y_test, y_test_pred)*100)


mean_squared_error(y_test, y_test_pred)


# Step 5: Saving the trained model for future use
model_filename = 'rf_model.pkl'
with open(model_filename, 'wb') as file:
    pickle.dump(rf_model, file)



print(f"Model saved as {model_filename}")
