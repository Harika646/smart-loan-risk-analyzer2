
import gradio as gr
import pickle

# Load the trained model
with open("model_columns.pkl", "rb") as f:
    model = pickle.load(f)

# Prediction function
def predict_risk(Gender, Married, Dependents, Education, Self_Employed, Credit_History):
    input_data = [
        int(Gender == "Male"),
        int(Married == "Yes"),
        int(Dependents),
        int(Education == "Graduate"),
        int(Self_Employed == "Yes"),
        float(Credit_History)
    ]
    prob = model.predict_proba([input_data])[0][1]
    risk = "❌ High Risk" if prob > 0.5 else "✅ Low Risk"
    return f"Predicted Risk: {risk}\nProbability of Default: {prob:.2f}"

# Gradio interface
demo = gr.Interface(
    fn=predict_risk,
    inputs=[
        gr.Radio(["Male", "Female"], label="Gender"),
        gr.Radio(["Yes", "No"], label="Married"),
        gr.Radio(["0", "1", "2", "3"], label="Dependents"),
        gr.Radio(["Graduate", "Not Graduate"], label="Education"),
        gr.Radio(["Yes", "No"], label="Self Employed"),
        gr.Radio(["1.0", "0.0"], label="Credit History")
    ],
    outputs="text",
    title="💼 Smart Risk Analyzer",
    description="""A powerful ML-powered tool to assess loan eligibility and predict the risk level of loan defaults based on applicant details. Built for financial institutions, analysts, and applicants to make informed decisions using real-world data inputs."""
)

# Launch the app
demo.launch()
