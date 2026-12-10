# CO2 + MOF-303 ML Dashboard

## Deploy on Streamlit Community Cloud
1. Upload `app.py` and `requirements.txt` to a GitHub repository.
2. Visit https://share.streamlit.io/ and sign in with GitHub.
3. Create app, select the repository and branch.
4. Set the main file path to `app.py`, then deploy.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Experimental CSV columns
Required: `initial_co2_ppm, temperature_c, humidity_pct, mof_mass_g, mof_thickness_mm, airflow_lpm, contact_time_s, final_co2_ppm`
Optional: `experiment_id` (recommended for independent-run evaluation).

## Scientific limitation
The starter model uses synthetic illustrative data, not measured MOF-303 performance. Upload real chamber measurements and evaluate on independent experimental runs before making scientific claims. Chamber reference volume: 7.5 L (20 x 15 x 25 cm).
