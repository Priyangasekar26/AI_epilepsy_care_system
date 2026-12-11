# AI-Driven Epilepsy Care System (Streamlit)
Run: `pip install -r requirements.txt` then `python -m streamlit run app.py`
Real data: put `eeg_ai_dataset.csv` (with a `label` column, 1 = seizure) in `data/`, delete the `model/` folder, rerun.
Without it the app runs in DEMO MODE on simulated EEG (first run trains the model, takes a few seconds).
Status: software prototype. No hardware, no real alerts. Classifies EEG segments; does not predict future seizures.
