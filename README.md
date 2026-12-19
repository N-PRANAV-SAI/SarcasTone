# SarcasTone

![CI](https://github.com/N-PRANAV-SAI/SarcasTone/actions/workflows/ci.yml/badge.svg)

Multimodal sarcasm detection app that compares spoken text semantics and vocal prosody when literal words contradict speaker tone.

## Live Demo
- App: https://sarcastone.streamlit.app/ (Streamlit free tier, first load may take ~30s if asleep)
- Walkthrough video: https://youtu.be/ajWecF73c9Q?si=8FCLYB4INP6qQ7DM

## Screenshots

| Overview | Multimodal Analysis | Model Comparison |
|---|---|---|
| ![SarcasTone Overview](assets/screenshots/home.png) | ![SarcasTone Workflow](assets/screenshots/demo-workflow.png) | ![SarcasTone Results](assets/screenshots/results.png) |

## Results

| Metric | Value | Sample Size / Setup | Caveat |
|---|---|---|---|
| DistilBERT (`text_model`) Accuracy | `67.10% ± 5.66%` (`0.6640` F1) | Stratified 5-fold CV, `N=690` balanced utterances (`results/model_comparison_results.json`) | Overlaps with Audio RBF-SVM interval; not clearly superior |
| Audio RBF-SVM (`audio_model`) Accuracy | `65.65% ± 1.63%` (`0.6552` F1) | 283-d Librosa features, stratified 5-fold CV, `N=690` | Interval overlaps DistilBERT; lowest variance across folds |
| Naive MLP Fusion (`multimodal_model`) Accuracy | `62.17% ± 3.82%` (`0.6195` F1) | Concatenated `[768 \|\| 283]` (1,051-d) MLP, stratified 5-fold CV, `N=690` | Trails unimodal DistilBERT due to modality imbalance/dimensionality |

## Architecture
- `distilbert-base-uncased` produces 768-d text embeddings; Librosa extracts 283-d acoustic features (MFCCs, Delta MFCCs, Mel bins, Delta Mels, Spectral Centroid).
- A Sentiment-Tone Incongruity Engine compares literal text polarity against acoustic valence estimates in the Streamlit UI.
- Artifacts are stored as `data/sarcasm_data.json`, pre-extracted `data/audio_features.p`, and `results/model_comparison_results.json`.
- Diagram: [docs/architecture.md](docs/architecture.md)

## Run Locally
```powershell
pip install -r requirements.txt
streamlit run app.py
python -m compileall app.py sarcastone
```

## Limitations & Known Issues
- **Small dataset & overlapping intervals:** With `N=690` TV-show utterances, DistilBERT (`67.10% ± 5.66%`) and RBF-SVM (`65.65% ± 1.63%`) have overlapping cross-validation intervals.
- **Naive fusion underperforms:** Simple `[768 || 283]` concatenation (`62.17% ± 3.82%`) trails unimodal DistilBERT; gated or cross-attention fusion has not been implemented yet.
- **No automated pytest suite:** The repo currently relies on syntax/import smoke checks and pre-computed evaluation artifacts.
- **Doc mismatch:** Earlier README text listed MLP hidden layers as `(256, 64)` while the trained checkpoint uses `(512, 256, 128)`.
