import os, io, joblib, uuid
from datetime import datetime
from typing import List, Optional

import pandas as pd
import statsmodels.api as sm
from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    mean_absolute_percentage_error,
)
from xgboost import XGBRegressor
from sqlalchemy.orm import Session

from database import SessionLocal, engine
from models import Base, ModelRegistry, InferenceData

# Setup
Base.metadata.create_all(bind=engine)
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

MODEL_DIR = "saved_models"
os.makedirs(MODEL_DIR, exist_ok=True)

cached_csv: Optional[str] = None
cached_filename: Optional[str] = None

# Regression models
models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(),
    "Lasso": Lasso(),
    "ElasticNet": ElasticNet(),
    "RandomForestRegressor": RandomForestRegressor(),
    "XGBRegressor": XGBRegressor(verbosity=0),
}


# ===========================================
# Helpers
# ===========================================
def _read_csv_with_auto_sep(file_content: str) -> pd.DataFrame:
    try:
        sample = "\n".join(file_content.splitlines()[:5])  # use a few lines for better accuracy
        dialect = csv.Sniffer().sniff(sample)
        sep = dialect.delimiter
    except Exception:
        sep = "," 
    df = pd.read_csv(io.StringIO(file_content), sep=sep)
    df.columns = df.columns.str.strip().str.lower()
    df.drop(columns=["timestamp"], inplace=True, errors="ignore")
    return df


def _df_from_upload_or_cache(file: Optional[UploadFile]) -> pd.DataFrame:
    """Reads file either from upload or cached memory, with auto separator detection."""
    global cached_csv
    if file is not None:
        content = file.file.read().decode()
        df = _read_csv_with_auto_sep(content)
        cached_csv = content
    elif cached_csv:
        df = _read_csv_with_auto_sep(cached_csv)
    else:
        raise ValueError("No CSV supplied and no cached CSV found.")
    return df

def save_inferences(db: Session, model_id: int, actuals, preds):
    last_inf = db.query(InferenceData).order_by(InferenceData.inference_id.desc()).first()
    next_inference_id = (last_inf.inference_id + 1) if last_inf else 1
    now = datetime.utcnow()
    for a, p in zip(actuals, preds):
        db.add(InferenceData(
            model_id=model_id,
            inference_id=next_inference_id,
            actual_value=float(a),  # FIXED: removed None check
            predicted_value=float(p),
            timestamp=now
        ))
    db.commit()


# ===========================================
# Routes
# ===========================================
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "model_options": list(models.keys())})


@app.post("/cache-file")
async def cache_file(file: UploadFile = File(...)):
    global cached_csv, cached_filename
    cached_csv = (await file.read()).decode()
    cached_filename = file.filename
    return {"status": "File uploaded", "filename": cached_filename}


@app.get("/get_columns")
async def get_columns():
    if not cached_csv:
        return {"columns": [], "models": list(models.keys())}
    df = _read_csv_with_auto_sep(cached_csv)
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    return {"columns": numeric_cols, "models": list(models.keys())}


@app.get("/get_models")
async def get_models():
    with SessionLocal() as db:
        entries = db.query(ModelRegistry).all()
        return {"models": [
            {"id": m.model_id, "name": m.user_model_name, "type": m.model_type}
            for m in entries
        ]}


# ===========================================
# TRAIN MODEL
# ===========================================
@app.post("/train_model")
async def train_model(
    file: Optional[UploadFile] = File(None),
    model_name: str = Form(...),
    custom_name: str = Form(...),
    input_vars: List[str] = Form(...),
    output_var: str = Form(...),
    split_ratio: int = Form(...)
):
    try:
        df = _df_from_upload_or_cache(file)
        df.columns = df.columns.str.strip().str.lower()
        input_vars = [c.strip().lower() for c in input_vars]
        output_var = output_var.strip().lower()

        # check duplicate name
        with SessionLocal() as db:
            if db.query(ModelRegistry).filter(ModelRegistry.user_model_name == custom_name).first():
                return {"status": "error", "error": f"Model name '{custom_name}' already exists."}

        # Check if columns exist
        missing_cols = [col for col in input_vars + [output_var] if col not in df.columns]
        if missing_cols:
            return {"status": "error", "error": f"Missing columns: {missing_cols}"}

        X, y = df[input_vars], df[output_var]

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_df = pd.DataFrame(X_scaled, columns=input_vars)

        #  feature selection 
        X_const = sm.add_constant(X_df)
        ols = sm.OLS(y, X_const).fit()
        pvals = ols.pvalues.drop("const", errors="ignore")
        selected_features = pvals[pvals <= 0.15].index.tolist()
        if not selected_features:
            return {"status": "error", "error": "No significant features (p <= 0.15)"}

       
        X_selected = X_df[selected_features]

        # Apply PCA on selected features
        pca = PCA()
        X_pca = pca.fit_transform(X_selected)

        split = max(0.1, min(0.9, split_ratio / 100))
        X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=(1 - split), random_state=42)

        if model_name not in models:
            return {"status": "error", "error": f"Unknown model {model_name}"}
        
        
        model_class = type(models[model_name])
        if model_name == "XGBRegressor":
            model = model_class(verbosity=0)
        else:
            model = model_class()
            
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        metrics = {
            "r2": round(r2_score(y_test, y_pred), 4),
            "mae": round(mean_absolute_error(y_test, y_pred), 4),
            "mse": round(mean_squared_error(y_test, y_pred), 4),
            "mape": round(mean_absolute_percentage_error(y_test, y_pred) * 100, 2)
        }

        fname = f"{model_name}_{uuid.uuid4().hex}.joblib"
        model_path = os.path.join(MODEL_DIR, fname)
        joblib.dump({
            "model": model,
            "scaler": scaler,
            "features": selected_features,
            "pca": pca,
            "output_var": output_var,
            "input_vars": input_vars,
            "scaler_features": input_vars
        }, model_path)

        
        with SessionLocal() as db:
            entry = ModelRegistry(
                model_type=model_name, 
                user_model_name=custom_name,
                selected_features=",".join(selected_features),
                split=float(split_ratio), 
                evaluation_metrics=str(metrics),
                model_path=model_path, 
                timestamp=datetime.utcnow()
            )
            db.add(entry)
            db.flush() 
            model_id = entry.model_id  
            save_inferences(db, model_id, y_test.tolist(), y_pred.tolist())
            db.commit()  

        return {
            "status": "success",
            "message": "Model trained",
            "model_id": model_id,  
            "custom_name": custom_name,
            "metrics": metrics,
            "selected_features": selected_features,
            "chart_data": {"actual": y_test.tolist(), "predicted": y_pred.tolist()}
        }
    
    except Exception as e:
        print(f"❌ ERROR in train_model: {e}")
        return JSONResponse(
            {"status": "error", "error": str(e)},
            status_code=500
        )

# ===========================================
# INFERENCE 
# ===========================================
@app.post("/inference")
async def run_inference(model_id: int = Form(...), file: UploadFile = File(...)):
    try:
        print("\n========== INFERENCE START ==========")

        # Load CSV
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents), sep=None, engine="python")
        df.columns = df.columns.str.strip().str.lower()
        print(f"CSV loaded: {df.shape}, cols={list(df.columns)}")

        # Fetch model entry
        with SessionLocal() as db:
            model_entry = db.query(ModelRegistry).filter(
                ModelRegistry.model_id == model_id
            ).first()
        if not model_entry:
            return {"status": "error", "error": f"Model {model_id} not found"}

        # Load bundle
        bundle = joblib.load(model_entry.model_path)
        model = bundle["model"]
        scaler = bundle["scaler"]
        pca = bundle["pca"]
        selected_features = bundle["features"]
        output_var = bundle.get("output_var")
        input_vars = bundle.get("input_vars", selected_features)
        scaler_features = bundle.get("scaler_features", input_vars)

        print(f"Selected features from training: {selected_features}")
        print(f"Original input vars from training: {input_vars}")
        print(f"Scaler expects features: {scaler_features}")
        print(f"Output variable from training: {output_var}")

        actual_scaler_features = None
        
        if hasattr(scaler, 'feature_names_in_'):
            actual_scaler_features = scaler.feature_names_in_.tolist()
            print(f"Scaler features from sklearn: {actual_scaler_features}")
        
        if actual_scaler_features is None:
            print("Auto-detecting scaler features...")
            
            all_numeric = df.select_dtypes(include=['number']).columns.tolist()

            feature_sets_to_try = [
                scaler_features,  
                all_numeric,      
                selected_features,
            ]
            
            for i, feature_set in enumerate(feature_sets_to_try):
                try:
                    missing = [f for f in feature_set if f not in df.columns]
                    if missing:
                        temp_df = df.copy()
                        for f in missing:
                            temp_df[f] = 0.0
                    else:
                        temp_df = df
                    
                    test_data = temp_df[feature_set].iloc[:1]  
                    scaler.transform(test_data)
                    
                    actual_scaler_features = feature_set
                    print(f"Found working feature set {i+1}: {actual_scaler_features}")
                    break
                    
                except Exception as e:
                    print(f"Feature set {i+1} failed: {feature_set}")
                    continue
        
        if actual_scaler_features is None:
            print("Using all available numeric features as fallback...")
            actual_scaler_features = df.select_dtypes(include=['number']).columns.tolist()
            print(f"Using all available numeric features: {actual_scaler_features}")

        missing_scaler_vars = [var for var in actual_scaler_features if var not in df.columns]
        if missing_scaler_vars:
            print(f"Missing scaler variables: {missing_scaler_vars} → filling with 0")
            for var in missing_scaler_vars:
                df[var] = 0.0

        X_for_scaler = df[actual_scaler_features]
        print(f"Data for scaler shape: {X_for_scaler.shape}, columns: {list(X_for_scaler.columns)}")
        
        
        X_scaled = scaler.transform(X_for_scaler)
        X_df = pd.DataFrame(X_scaled, columns=actual_scaler_features)
        
        X_selected = X_df[selected_features]
        print(f"Selected features shape: {X_selected.shape}")

        if X_selected.isnull().any().any():
            X_selected=X_selected.fillna(X_selected.mean())
        
        X_pca = pca.transform(X_selected)
        print(f"PCA transform done: {X_pca.shape}")

        preds = model.predict(X_pca)
        print(f"Predictions generated: {len(preds)} values")
        
        chart_data = {"predicted": preds.tolist()}

        if output_var and output_var in df.columns:
            print(f"Output variable '{output_var}' found - adding to graph")
            actuals = pd.to_numeric(df[output_var], errors="coerce")
            
            valid_indices = ~actuals.isna()
            actuals_clean = actuals[valid_indices].tolist()
            if actuals_clean:
                chart_data["actual"] = actuals_clean
                print(f"Added {len(actuals_clean)} actual values to graph")
        else:
            print(f"No '{output_var}' column found - showing predictions only")

        return {
            "status": "success",
            "message": f"Inference completed on {len(preds)} samples",
            "chart_data": chart_data
        }

    except Exception as e:
        print(f"ERROR in inference: {e}")
        return JSONResponse(
            {"status": "error", "error": str(e)},
            status_code=500
        )