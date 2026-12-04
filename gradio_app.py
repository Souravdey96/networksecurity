import os
import sys
import pandas as pd
import gradio as gr
import spaces

from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.pipeline.training_pipeline import TrainingPipeline
from networksecurity.utils.main_utils.utils import load_object
from networksecurity.utils.ml_utils.model.estimator import NetworkModel


@spaces.GPU
def predict_csv(file_obj):
    try:
        if file_obj is None:
            return None, None, "Please upload a CSV file."

        file_path = file_obj.name if hasattr(file_obj, "name") else file_obj
        df = pd.read_csv(file_path)

        feature_df = df.drop(columns=["Result"]) if "Result" in df.columns else df

        preprocessor = load_object("final_model/preprocessor.pkl")
        final_model = load_object("final_model/model.pkl")
        network_model = NetworkModel(preprocessor=preprocessor, model=final_model)

        y_pred = network_model.predict(feature_df)
        df["predicted_column"] = y_pred

        os.makedirs("prediction_output", exist_ok=True)
        output_path = os.path.join("prediction_output", "output.csv")
        df.to_csv(output_path, index=False)

        return df, output_path, f"Prediction completed for {len(df)} rows."
    except Exception as e:
        raise NetworkSecurityException(e, sys)


def run_training():
    try:
        train_pipeline = TrainingPipeline()
        train_pipeline.run_pipeline()
        return "Training pipeline completed successfully!"
    except Exception as e:
        return f"Training failed: {e}"


with gr.Blocks(title="Network Security Phishing Detection") as demo:
    gr.Markdown("# Network Security Phishing Detection")
    gr.Markdown("Upload a CSV file to run predictions using the trained model, or trigger the training pipeline.")

    with gr.Tab("Predict"):
        csv_input = gr.File(label="Upload CSV File", file_types=[".csv"])
        predict_btn = gr.Button("Run Prediction", variant="primary")
        status_out = gr.Textbox(label="Status", interactive=False)
        table_out = gr.Dataframe(label="Predictions")
        file_out = gr.File(label="Download output.csv")

        predict_btn.click(
            fn=predict_csv,
            inputs=[csv_input],
            outputs=[table_out, file_out, status_out],
        )

    with gr.Tab("Train"):
        train_btn = gr.Button("Run Training Pipeline", variant="secondary")
        train_status = gr.Textbox(label="Training Status", interactive=False)
        train_btn.click(fn=run_training, inputs=[], outputs=[train_status])


if __name__ == "__main__":
    demo.launch()
