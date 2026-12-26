# Crop Yield Estimator

An English-language Streamlit app that estimates crop yield in quintals per acre. It reads `crop_yield.csv` from the same folder and trains the Gradient Boosting Regressor used in `11.ipynb`.

## Run on Windows

Open PowerShell and move to the folder containing these files. If you downloaded or copied the `outputs` folder from this project, replace the example path with its actual location:

```powershell
cd "C:\path\to\outputs"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks virtual environment activation, run this once in that PowerShell window, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Streamlit will show a local address in the terminal and usually open it in your browser. Stop the app with `Ctrl+C` in the terminal.

## Files

- `app.py` — interactive app and model training code.
- `crop_yield.csv` — dataset used by the app; keep it beside `app.py`.
- `requirements.txt` — Python packages needed to run the app.

The notebook uses `GradientBoostingRegressor`. It does not define a voting model, so the app follows the model actually present in the notebook.


## Author

Abhinav Guleria and abhinavguleria08-code

## Live Demo

You can access my demo from here - https://crop-yield-prediction-using-machine-learning-ks7ow94tgm73g7icc.streamlit.app/
