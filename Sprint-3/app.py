from flask import Flask, request, render_template
import pickle

import pandas

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/input')
def home():
    return render_template('input_form.html')
@app.route('/result', methods=['POST'])
def result():
    # Collect and validate the input
    Gender = int(request.form.get('Gender'))
    age = int(request.form.get('age'))
    type_of_travel = int(request.form.get('type_of_travel'))
    customer_class = int(request.form.get('customer_class'))
    inflight_wifi_service = int(request.form.get('inflight_wifi_service'))
    ease_of_online_booking = int(request.form.get('ease_of_online_booking'))
    food_and_drink = int(request.form.get('food_and_drink'))
    online_boarding = int(request.form.get('online_boarding'))
    seat_comfort = int(request.form.get('seat_comfort'))
    inflight_entertainment = int(request.form.get('inflight_entertainment'))
    leg_room_service = int(request.form.get('leg_room_service'))
    baggage_handling = int(request.form.get('baggage_handling'))

    input_features = [[ Gender,age, type_of_travel, customer_class, inflight_wifi_service,
                       ease_of_online_booking, food_and_drink, online_boarding, seat_comfort,
                       inflight_entertainment, leg_room_service, baggage_handling]]

    # Convert to DataFrame and specify column names
    input_features = pandas.DataFrame(input_features, columns=[ 'Gender','age', 'type_of_travel',
                                                               'customer_class', 'inflight_wifi_service',
                                                               'ease_of_online_booking', 'food_and_drink',
                                                               'online_boarding', 'seat_comfort',
                                                               'inflight_entertainment', 'leg_room_service',
                                                               'baggage_handling'])

    # Load the model
    with open('rf_model.pkl', 'rb') as model_file:
        rf = pickle.load(model_file)

    # Feature matching check
    trained_features = rf.feature_names_in_
    new_features = input_features.columns

    missing_features = [feature for feature in trained_features if feature not in new_features]
    extra_features = [feature for feature in new_features if feature not in trained_features]
    mismatched_order = any(trained_features[i] != new_features[i] for i in range(len(trained_features)))

    if missing_features or extra_features or mismatched_order:
        # Print mismatch details to the terminal
        print("Feature mismatch detected!")
        if missing_features:
            print("Missing features in new data:", missing_features)
        if extra_features:
            print("Extra features in new data:", extra_features)
        if mismatched_order:
            print("The feature order does not match.")
            print("Expected order:", trained_features)
            print("Received order:", new_features)

        return "Error: Feature mismatch detected! Please check the terminal for details."

    # Make the prediction
    prediction = rf.predict(input_features)
    result = prediction[0]

    return render_template('result.html', res=result)


   

if __name__ == '__main__':
    app.run(debug=True)
