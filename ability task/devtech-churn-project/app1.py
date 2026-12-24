import gradio as gr
import joblib
import pandas as pd

model = joblib.load("models/churn_model.joblib")

def predict_churn(
    gender, senior_citizen, partner, dependents, tenure,
    phone_service, multiple_lines, internet_service,
    online_security, online_backup, device_protection,
    tech_support, streaming_tv, streaming_movies,
    contract, paperless_billing, payment_method,
    monthly_charges, total_charges
):
    service_cols = [
        phone_service, multiple_lines, online_security, online_backup,
        device_protection, tech_support, streaming_tv, streaming_movies
    ]
    num_services = sum(1 for val in service_cols if val == "Yes")
    autopay = "Yes" if "automatic" in payment_method.lower() else "No"

    row = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "num_services": num_services,
        "autopay": autopay,
    }])

    pred = model.predict(row)[0]
    prob = model.predict_proba(row)[0][1] if hasattr(model, "predict_proba") else None

    label = "Likely to Churn (Yes)" if pred in [1, "Yes"] else "Likely to Stay (No)"
    if prob is not None:
        return f"{label}  —  Churn Probability: {prob:.1%}"
    return label

demo = gr.Interface(
    fn=predict_churn,
    inputs=[
        gr.Dropdown(["Male", "Female"], label="Gender", value="Male"),
        gr.Dropdown(["No", "Yes"], label="Senior Citizen", value="No"),
        gr.Dropdown(["No", "Yes"], label="Partner", value="No"),
        gr.Dropdown(["No", "Yes"], label="Dependents", value="No"),
        gr.Slider(0, 72, step=1, label="Tenure (Months)", value=12),
        gr.Dropdown(["Yes", "No"], label="Phone Service", value="Yes"),
        gr.Dropdown(["No", "Yes"], label="Multiple Lines", value="No"),
        gr.Dropdown(["DSL", "Fiber optic", "No"], label="Internet Service", value="Fiber optic"),
        gr.Dropdown(["No", "Yes"], label="Online Security", value="No"),
        gr.Dropdown(["No", "Yes"], label="Online Backup", value="No"),
        gr.Dropdown(["No", "Yes"], label="Device Protection", value="No"),
        gr.Dropdown(["No", "Yes"], label="Tech Support", value="No"),
        gr.Dropdown(["No", "Yes"], label="Streaming TV", value="No"),
        gr.Dropdown(["No", "Yes"], label="Streaming Movies", value="No"),
        gr.Dropdown(["Month-to-month", "One year", "Two year"], label="Contract", value="Month-to-month"),
        gr.Dropdown(["Yes", "No"], label="Paperless Billing", value="Yes"),
        gr.Dropdown([
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ], label="Payment Method", value="Electronic check"),
        gr.Number(label="Monthly Charges", value=70.0),
        gr.Number(label="Total Charges", value=840.0),
    ],
    outputs=gr.Textbox(label="Prediction"),
    title="Telco Customer Churn Predictor",
    description="Enter customer details to predict whether they will churn."
)

if __name__ == "__main__":
    demo.launch()