import json
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import gradio as gr
from pathlib import Path
from PIL import Image
from chronos import BaseChronosPipeline

OUTPUT_DIR = Path("paper_outputs") if Path("paper_outputs").exists() else Path(".")

def load_csv_safe(filename):
    path = OUTPUT_DIR / filename
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame({"Message": [f"{filename} has not been generated yet. Please run the previous cells first."]})

def load_img_safe(filename):
    path = OUTPUT_DIR / filename
    if path.exists():
        return Image.open(path)
    return None

def load_meta_safe():
    path = OUTPUT_DIR / "Reproducibility_Metadata.json"
    if path.exists():
        with open(path, "r") as f:
            return json.load(f)
    return {"Info": "Metadata file not found."}

def get_forecast_array(pipe, ctx_1d, prediction_length=4, quantile_levels=None):
    if quantile_levels is None:
        quantile_levels = [0.1, 0.5, 0.9]

    model_device = next(pipe.model.parameters()).device
    ctx_tensor = torch.tensor(ctx_1d, dtype=torch.float32, device=model_device)

    with torch.no_grad():
        if hasattr(pipe, "predict_quantiles"):
            try:
                out = pipe.predict_quantiles(
                    inputs=ctx_tensor,
                    prediction_length=prediction_length,
                    quantile_levels=quantile_levels,
                )
            except TypeError:
                out = pipe.predict_quantiles(
                    context=ctx_tensor,
                    prediction_length=prediction_length,
                    quantile_levels=quantile_levels,
                )

            quantiles = out[0] if isinstance(out, (tuple, list)) else out
            q_np = quantiles.detach().cpu().numpy()
            if q_np.ndim == 3:
                q_np = q_np[0]
            return q_np[:prediction_length, :len(quantile_levels)]

        elif hasattr(pipe, "predict"):
            try:
                samples = pipe.predict(inputs=ctx_tensor, prediction_length=prediction_length)
            except TypeError:
                samples = pipe.predict(context=ctx_tensor, prediction_length=prediction_length)

            s_np = samples.detach().cpu().numpy()
            if s_np.ndim == 3:
                s_np = s_np[0]
            s_np = s_np[:, :prediction_length]

            q10 = np.percentile(s_np, 10, axis=0)
            q50 = np.median(s_np, axis=0)
            q90 = np.percentile(s_np, 90, axis=0)
            return np.column_stack([q10, q50, q90])

        else:
            raise AttributeError("Pipeline does not expose predict_quantiles or predict.")

def load_weights_from_dir(model, weights_dir):
    safetensors_path = weights_dir / "model.safetensors"
    bin_path = weights_dir / "pytorch_model.bin"

    if safetensors_path.exists():
        from safetensors.torch import load_file
        state_dict = load_file(str(safetensors_path), device="cpu")
    elif bin_path.exists():
        state_dict = torch.load(str(bin_path), map_location="cpu")
    else:
        raise FileNotFoundError("Neither model.safetensors nor pytorch_model.bin was found.")

    model.load_state_dict(state_dict, strict=False)
    return model

_CACHED_PIPE = {"key": None, "pipe": None, "label": None}

def load_forecast_pipeline():
    pruned_dir = OUTPUT_DIR / "selected_pruned_model"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = load_meta_safe()
    base_repo = meta.get("model_repo_id", "amazon/chronos-bolt-small")
    selected_layers = meta.get("selected_pruned_layers", None)

    cache_key = (base_repo, str(selected_layers), pruned_dir.exists(), device)
    if _CACHED_PIPE["key"] == cache_key and _CACHED_PIPE["pipe"] is not None:
        return _CACHED_PIPE["pipe"], _CACHED_PIPE["label"]

    try:
        pipe = BaseChronosPipeline.from_pretrained(base_repo, device_map=device, torch_dtype=torch.float32)
    except TypeError:
        pipe = BaseChronosPipeline.from_pretrained(base_repo, device_map=device)

    model_label = f"Base ({base_repo})"

    if selected_layers is not None and hasattr(pipe.model, "encoder") and hasattr(pipe.model.encoder, "block"):
        keep_layers = int(selected_layers)
        if 1 <= keep_layers <= len(pipe.model.encoder.block):
            pipe.model.encoder.block = torch.nn.ModuleList(list(pipe.model.encoder.block[:keep_layers]))
            if hasattr(pipe.model, "config") and hasattr(pipe.model.config, "num_layers"):
                pipe.model.config.num_layers = keep_layers
            model_label = f"Pruned {base_repo} ({keep_layers} Layers)"

    if pruned_dir.exists():
        try:
            load_weights_from_dir(pipe.model, pruned_dir)
            pipe.model.to(device)
            model_label += " + Saved Weights"
        except Exception as e:
            model_label += f" [Weight load skipped: {e}]"

    pipe.model.eval()
    _CACHED_PIPE["key"] = cache_key
    _CACHED_PIPE["pipe"] = pipe
    _CACHED_PIPE["label"] = model_label
    return pipe, model_label

def build_forecast_chart(ctx_1d, q_np):
    hist_len = len(ctx_1d)
    hist_x = np.arange(-hist_len + 1, 1)
    fut_x = np.arange(1, len(q_np) + 1)
    fut_labels = [f"Week +{i}" for i in range(1, len(q_np) + 1)]

    q10 = q_np[:, 0]
    q50 = q_np[:, 1]
    q90 = q_np[:, 2]

    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.plot(hist_x, ctx_1d, marker="o", color="#1f4e79", linewidth=2.0, label="Historical Demand (Kgs)")

    conn_x = np.concatenate([[hist_x[-1]], fut_x])
    conn_med = np.concatenate([[ctx_1d[-1]], q50])
    conn_low = np.concatenate([[ctx_1d[-1]], q10])
    conn_high = np.concatenate([[ctx_1d[-1]], q90])

    ax.plot(conn_x, conn_med, marker="s", linestyle="--", color="#0f766e", linewidth=2.0, label="Median Forecast (q50)")
    ax.fill_between(conn_x, conn_low, conn_high, color="#0f766e", alpha=0.18, label="80% Prediction Interval (q10-q90)")
    ax.axvline(0.5, color="#64748b", linestyle=":", linewidth=1.2, label="Forecast Origin")

    all_ticks = list(hist_x) + list(fut_x)
    all_labels = [f"W{i}" for i in hist_x] + fut_labels
    ax.set_xticks(all_ticks)
    ax.set_xticklabels(all_labels, rotation=25, ha="right", fontsize=8.5)
    ax.set_ylabel("Quantity (Kgs)")
    ax.set_title("KILO-CAST: 4-Week Textile Demand Forecast & Uncertainty Band")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    return fig

def build_planning_summary(q_np):
    q10 = q_np[:, 0]
    q50 = q_np[:, 1]
    q90 = q_np[:, 2]

    total_med = float(np.sum(q50))
    total_low = float(np.sum(q10))
    total_high = float(np.sum(q90))
    avg_weekly_med = float(np.mean(q50))
    peak_idx = int(np.argmax(q50))
    peak_week = f"Week +{peak_idx + 1}"
    peak_val = float(q50[peak_idx])
    suggested_buffer = float(np.sum(np.maximum(0.0, q90 - q50)))

    return pd.DataFrame([
        {"Planning Metric": "4-Week Total Baseline Target (Median)", "Value (Kgs)": round(total_med, 2), "Notes": "Sum of q50 across Week +1 to Week +4"},
        {"Planning Metric": "Average Weekly Demand Target", "Value (Kgs)": round(avg_weekly_med, 2), "Notes": "Mean weekly median forecast over 4 weeks"},
        {"Planning Metric": "Peak Demand Week (Median)", "Value (Kgs)": f"{peak_week} ({round(peak_val, 2)} Kgs)", "Notes": "Highest projected weekly workload"},
        {"Planning Metric": "4-Week Conservative Lower Bound (q10)", "Value (Kgs)": round(total_low, 2), "Notes": "Lower 10% scenario cumulative volume"},
        {"Planning Metric": "4-Week High-Demand Upper Bound (q90)", "Value (Kgs)": round(total_high, 2), "Notes": "Upper 90% scenario cumulative volume"},
        {"Planning Metric": "Suggested 4-Week Upside Buffer (q90 - q50)", "Value (Kgs)": round(suggested_buffer, 2), "Notes": "Extra material/capacity buffer above median"},
    ])

def run_live_forecast(history_str):
    empty_fig = plt.figure(figsize=(9.5, 4.2))
    plt.close(empty_fig)
    try:
        if not history_str or not history_str.strip():
            return "Please enter comma-separated weekly demand values.", pd.DataFrame(), pd.DataFrame(), empty_fig

        vals = [float(x.strip()) for x in history_str.split(",") if x.strip()]
        if len(vals) < 8:
            return "Please provide at least 8 weeks of data (separated by commas).", pd.DataFrame(), pd.DataFrame(), empty_fig

        ctx_1d = np.asarray(vals[-52:], dtype=np.float32)
        if not np.isfinite(ctx_1d).all():
            return "Input contains NaN or infinite values; please enter valid numbers.", pd.DataFrame(), pd.DataFrame(), empty_fig

        pipe, model_label = load_forecast_pipeline()
        q_np = get_forecast_array(pipe, ctx_1d, prediction_length=4, quantile_levels=[0.1, 0.5, 0.9])

        df_out = pd.DataFrame({
            "Forecast_Week": [f"Week +{i}" for i in range(1, 5)],
            "Lower_10%_Kgs": np.round(q_np[:, 0], 2),
            "Median_Forecast_Kgs": np.round(q_np[:, 1], 2),
            "Upper_90%_Kgs": np.round(q_np[:, 2], 2),
        })

        summary_df = build_planning_summary(q_np)
        fig = build_forecast_chart(ctx_1d, q_np)

        status_msg = f"4-week forecast generated successfully | Input window: {len(ctx_1d)} weeks | Model: {model_label}"
        return status_msg, df_out, summary_df, fig

    except Exception as e:
        return f"Error: {type(e).__name__}: {str(e)}", pd.DataFrame(), pd.DataFrame(), empty_fig

default_series = "1250, 1340, 1180, 1420, 1510, 1490, 1380, 1600, 1550, 1470, 1620, 1710"
if (OUTPUT_DIR / "Table_Weekly_Aggregated_Data.csv").exists():
    _w = pd.read_csv(OUTPUT_DIR / "Table_Weekly_Aggregated_Data.csv").dropna(subset=["target"])
    if len(_w) >= 8:
        default_series = ", ".join([str(round(float(x), 1)) for x in _w["target"].tail(16).tolist()])

with gr.Blocks(theme=gr.themes.Soft(), title="KILO-CAST — Textile Demand Forecasting") as demo:
    gr.Markdown("""
    # 🧵 KILO-CAST: Leakage-Safe Weekly Textile Demand Forecasting & Depth Pruning
    *Kilogram-scale 4-week demand forecasting, multi-model foundation benchmarking, and progressive encoder pruning*
    """)

    with gr.Tabs():
        with gr.Tab("📊 1. Data Audit & Weekly Series"):
            gr.Markdown("### Data Split Audit (`Table_1_Data_Audit.csv`)")
            gr.Dataframe(value=load_csv_safe("Table_1_Data_Audit.csv"), interactive=False)
            gr.Markdown("### Weekly Aggregated Textile Demand (`Figure_1_Weekly_Series.png`)")
            gr.Image(value=load_img_safe("Figure_1_Weekly_Series.png"), label="Weekly Series")

        with gr.Tab("🏆 2. Stage 1: 5-Model Benchmark"):
            gr.Markdown("### Zero-Shot Validation Comparison (`Table_2`)")
            gr.Dataframe(value=load_csv_safe("Table_2_5Model_Validation_Comparison.csv"), interactive=False)
            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### Paired Block-Bootstrap vs Winner")
                    gr.Dataframe(value=load_csv_safe("Table_2b_Stage1_Bootstrap_vs_Winner.csv"), interactive=False)
                with gr.Column():
                    gr.Markdown("#### Naive Baselines")
                    gr.Dataframe(value=load_csv_safe("Table_2c_Validation_Baselines.csv"), interactive=False)
            gr.Image(value=load_img_safe("Figure_2_5Model_Comparison.png"), label="5-Model Validation WAPE")

        with gr.Tab("✂️ 3. Stage 2: Depth Pruning"):
            gr.Markdown("### Progressive Encoder-Depth Pruning Summary (`Table_3b`)")
            gr.Dataframe(value=load_csv_safe("Table_3b_Pruning_Depth_Summary.csv"), interactive=False)
            gr.Image(value=load_img_safe("Figure_3_Pruning_Tradeoff.png"), label="Accuracy vs Parameter Count")

        with gr.Tab("🎯 4. Stage 3: Final Test Evaluation"):
            gr.Markdown("### Final Test Set Comparison (`Table_4`)")
            gr.Dataframe(value=load_csv_safe("Table_4_Final_Test_Comparison.csv"), interactive=False)
            gr.Markdown("### Test Set 2% Tolerance Check (`Table_5`)")
            gr.Dataframe(value=load_csv_safe("Table_5_Pruning_Test_Tolerance_Check.csv"), interactive=False)
            gr.Image(value=load_img_safe("Figure_4_Test_Forecast_Overlay.png"), label="Test Set Forecast Overlay")

        with gr.Tab("🔮 5. Live 4-Week Forecaster"):
            gr.Markdown("""
            ### Forecast Upcoming Weekly Demand & Production/Inventory Summary
            Enter comma-separated weekly `QUANTITIES_Kgs` values below (minimum 8 weeks, up to 52 weeks).
            """)
            inp_box = gr.Textbox(
                label="Historical Weekly Quantities (Kgs)",
                value=default_series,
                lines=3
            )
            btn_predict = gr.Button("Generate 4-Week Forecast", variant="primary")
            status_txt = gr.Textbox(label="Status", interactive=False)

            with gr.Row():
                with gr.Column():
                    out_table = gr.Dataframe(label="4-Week Forecast Output (with 80% Prediction Interval)")
                with gr.Column():
                    summary_table = gr.Dataframe(label="Production & Inventory Planning Summary", interactive=False)

            out_plot = gr.Plot(label="Historical vs. 4-Week Forecast Chart")

            btn_predict.click(
                fn=run_live_forecast,
                inputs=inp_box,
                outputs=[status_txt, out_table, summary_table, out_plot]
            )

        with gr.Tab("⚙️ 6. Reproducibility Metadata"):
            gr.JSON(value=load_meta_safe(), label="Experiment Configuration & Results")

if __name__ == "__main__":
    demo.launch(share=True, debug=False)
