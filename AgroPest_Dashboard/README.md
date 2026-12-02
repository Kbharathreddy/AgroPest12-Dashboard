# AgroPest-12 | Edge Intelligence

Presentation dashboard for the **Edge-Based Smart Agriculture Monitoring System**. Three trained models, a verified 40-image benchmark gallery, and the corrected YOLO11n Jetson deployment evidence. All graphics and data are local. No API key, cloud service, or GPU is needed for the recorded evidence dashboard.

## Quickest way to present (no installation)

Open `Presentation_Offline.html` in Chrome, Edge or Firefox. It is self-contained: charts, metrics and 40 original benchmark images are embedded. It works without internet. Select an image, filter by ground-truth class, change confidence (0.25–0.95), and compare all three saved detections. The HTML edition does not execute the models.

## Full Streamlit application (recommended for live image uploads)

Extract the complete ZIP to a folder. Do not run it directly inside the archive. Install Python 3.10–3.12 (recommended; the reference environment here is not Jetson's Python 3.8). Open a terminal in the extracted folder, then run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501 if your browser does not open automatically. On Windows, `Start_Dashboard.bat` runs those commands for you. On Linux/macOS, `bash start_dashboard.sh` does the same. Internet is required only for the first dependency installation; subsequent runs are local. If dependency installation fails, use the offline HTML version. This is a laptop demonstration app, not a TensorRT or Jetson deployment script. `Start_Dashboard.ipynb` also provides a local Jupyter launcher. Kaggle does not directly expose a Streamlit server as a normal notebook output; use the local app or download the HTML instead of relying on a public tunnel.

### Presentation sections

1. **Executive overview:** project, team, model strengths and accuracy/complexity trade-off.
2. **Dataset & methodology:** original split, class distribution, protocol and frozen-manifest checks.
3. **Model comparison:** standardized metrics, TP/FP/FN, actual ONNX sizes and per-class heatmap.
4. **Image comparison lab:** 40 hash-verified benchmark images, ground truth and saved predictions from all three models; confidence filtering and downloadable comparisons.
5. **Training & evaluation gallery:** convergence history, within-model loss, original plots, native curves and sample predictions. Ritu's extra notebook graphs and comparison images are extracted from its executed cell outputs.
6. **Jetson performance:** final corrected CPU/GPU latency, FPS, memory, percentiles, raw latency distribution, matched boxes, sustained telemetry and offline demonstration.
7. **Live ONNX inference:** optional CPU execution of the three supplied ONNX exports on a built-in, uploaded or original full-test image. The full 546 raw images are not supplied. If you have them locally, choose Local full test dataset and enter the `test/images` folder. File hashes are checked before ground truth is used. No external upload service is involved.
8. **Research evidence:** provenance, export metadata, experiment protocol and verification scope.

### Evidence and interpretation

- Dataset: original training split 11,502, validation 1,095, test 546, total 13,143; 689 test boxes. Written corrected protocol requires 11,500 training images, but actual experiments retained two identified train-test leakage pairs.
- YOLOv10n and RT-DETR-R18 local full-test hashes match the frozen manifest; annotations match after rounding coordinates to 0.001 px. All 40 included original benchmark image hashes match. YOLO11n full-test prediction JSON and manifest were not present in the provided ZIP. Its standardized metrics/per-class table came from the executed notebook; AP values have display rounding. Saved gallery uses YOLO11n's actual Jetson GPU benchmark detections (46 boxes), alongside YOLOv10n and RT-DETR's saved full-test predictions. The gallery is therefore mixed-backend and limited to confidence >= 0.25.
- Only YOLO11n has measured Jetson hardware evidence. CPU ONNX Runtime vs GPU NVIDIA PyTorch CUDA are different backend configurations. The preliminary zero-output CPU benchmark is deliberately excluded. Memory is peak process RSS, not total GPU memory. No measured power/energy, cloud latency or TensorRT results. The 50W mode is not a power reading. Telemetry is a separate sustained run.
- Optimizers, augmentations, resize, validation metric and loss definitions differ. GFLOPs are reported under differing conventions (RT-DETR lower bound); RT-DETR checkpoint size 40.17 MB is FP16-equivalent, actual FP32 weight size 80.55 MB.
- YOLOv10n ONNX raw parity was strong; YOLO11n export parity initially checked counts/classes and Jetson later matched 46 boxes; RT-DETR ONNX export reported numerical discrepancies despite count agreement. Live ONNX CPU predictions are a separate reference demonstration, not a repeat of standardized scores or Jetson timing. Do not claim full parity for RT-DETR.

### Validation performed when assembling this dashboard

- Checked all three ZIP archives, verified Jetson archive SHA-256, verified the 40 original benchmark image hashes, checked frozen annotation signatures and hashes for the two supplied complete full-test manifests.
- Extracted metrics and per-class data from source artifacts and executed notebook tables; confirmed 20 recorded training epochs for all models.
- Rendered all 40 Python gallery composites and checked app/core Python compilation. Offline HTML uses embedded Plotly and canvas rendering. Streamlit and ONNX Runtime could not be installed in the authoring sandbox, so full live app/ONNX runtime testing remains to be done on your laptop. Use offline HTML as a reliable dependency-free alternative; no model weights were modified.

All data, charts and ONNX files are derived from your supplied artifacts. Check dataset/model redistribution terms before publishing this bundle publicly. No access tokens are included.
