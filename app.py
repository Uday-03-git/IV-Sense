#!/usr/bin/env python3
"""
Single-file IVF Streamlit dashboard + CLI training (app.py)

Features:
 - CLI training: python app.py <dataset.csv>
 - Streamlit UI: Login/Signup (pyrebase), Firestore patient dashboard,
   Realtime RTDB wearable dashboard, Google Drive upload (optional),
   AI Insights (optional via OpenAI + pre-saved model).
 - Defensive: missing credentials/services show UI messages without crashing.
"""
# imports (already in your code)


# Then follow with your page function declarations and Streamlit routing...
# RTDB initialization: create a separate "named" app so databaseURL is explicit and never None


import os
import sys
import io
import json
import pickle
import datetime
import requests
import pandas as pd
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import time
import matplotlib.pyplot as plt
import uuid 
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score
)
import os
USE_GPU = False
# Try to detect GPU availability for CatBoost / LightGBM / XGBoost
try:
    import torch
    USE_GPU = torch.cuda.is_available()
except Exception:
    USE_GPU = False

print(f"GPU available: {USE_GPU}")

# Optional ML libraries — try gracefully

try:
    from catboost import CatBoostClassifier, Pool
    CATBOOST_AVAILABLE = True
except Exception:
    CatBoostClassifier = None
    Pool = None
    CATBOOST_AVAILABLE = False

try:
    from lightgbm import LGBMClassifier
    LGBM_AVAILABLE = True
except Exception:
    LGBM_AVAILABLE = False
    LGBMClassifier = None

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False
    XGBClassifier = None

from sklearn.ensemble import RandomForestClassifier

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except Exception:
    SMOTE_AVAILABLE = False
    SMOTE = None

# Globals
TRAIN_DATASET_PATH = "/Users/apple/Desktop/uu/web/train_data.csv"
MODEL_FILE = "ivf_model.pkl"
METADATA_FILE = "ivf_metadata.json"
FORCE_RETRAIN = False

# ----------------------------
# Config & file paths (adjust as needed)
# ----------------------------
PREDICTION_FEATURES = [
    "Gender",
    "Age",
    "Partner Age",
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Stress Level",
    "Blood Pressure",
    "BMI Category",
    "Heart Rate",
    "Daily Steps",
    "Sleep Disorder",
    "Total number of previous IVF cycles",
    "Total number of previous DI cycles",
    "Total number of previous pregnancies - IVF and DI",
    "Total number of previous live births - IVF or DI",
    "Causes of infertility - tubal disease",
    "Causes of infertility - ovulatory disorder",
    "Causes of infertility - male factor",
    "Causes of infertility - endometriosis",
    "Main reason for producing embroys storing eggs",
    "Stimulation used",
    "Type of treatment - IVF or DI",
    "Specific treatment type",
    "PGT-M treatment",
    "PGT-A treatment",
    "Elective single embryo transfer",
    "Egg source",
    "Sperm source",
    "Fresh cycle",
    "Frozen cycle",
    "Total embryos created",
    "Embryos transferred"
]

# Files / env defaults
FIRESTORE_SERVICE_ACCOUNT = os.getenv("SERVICE_ACCOUNT_FILE", "service_account.json")
RTDB_SERVICE_ACCOUNT = os.getenv("RTDB_SERVICE_ACCOUNT_FILE", "rtdb_service_account.json")
RTDB_URL_ENV = os.getenv("RTDB_URL", "")
MODEL_FILE = "ivf_model.pkl"
METADATA_FILE = "model_metadata.json"
CLIENT_SECRET_FILE = "client_secret.json"
TOKEN_PICKLE = "token.pickle"
DRIVE_FOLDER_ID = os.getenv("DRIVE_FOLDER_ID", "1vcwVj8fGpVPL-2gfo1U3iFgZQl7wjKPd")


TRAIN_DATASET_PATH = os.getenv("TRAIN_DATASET_PATH", "/Users/apple/Desktop/uu/web/train_data.csv")
FORCE_RETRAIN = os.getenv("FORCE_RETRAIN", "0") == "1"

# A robust default RTDB URL (the one you provided).
HARDCODED_DEFAULT_RTDB_URL = "https://ivf-dashboard-default-rtdb.firebaseio.com/"

# Pyrebase web config for client-style auth (optional)
FIREBASE_WEB_CONFIG = {
    "apiKey": "AIzaSyBtO0YqC0jt9TpRtOAPb4Ga69n48d_yyw4",
    "authDomain": "ivf-dashboard.firebaseapp.com",
    "projectId": "ivf-dashboard",
    "storageBucket": "ivf-dashboard.appspot.com",
    "messagingSenderId": "879732391227",
    "appId": "1:879732391227:web:1b0215a2266eb7cfb98b1e",
    "databaseURL": HARDCODED_DEFAULT_RTDB_URL
}
# ----------------------------
# Training helpers (kept from original, defensive)
# ----------------------------
def prepare_data(df: pd.DataFrame, features: list):
    X = df[features].copy()
    y = df["Live birth occurrence"].copy()
    categorical_cols = []
    for col in X.columns:
        if X[col].dtype == object or str(X[col].dtype).startswith("category"):
            categorical_cols.append(col)
            X[col] = X[col].astype(str).fillna("N/A")
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce")
    X = X.fillna(-999)
    y = pd.to_numeric(y, errors="coerce").fillna(0).astype(int)
    return X, y, categorical_cols

def _calc_scale_pos_weight(y_train: pd.Series) -> float:
    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    if pos == 0:
        return 1.0
    return max(1.0, neg / max(1, pos))

def train_or_retrain_model_if_needed():
    global TRAIN_DATASET_PATH
    try:
        if not os.path.exists(TRAIN_DATASET_PATH):
            print("ℹ️ No training dataset found. Skipping auto-retrain.")
            return

        ds_mtime = os.path.getmtime(TRAIN_DATASET_PATH)
        model_mtime = os.path.getmtime(MODEL_FILE) if os.path.exists(MODEL_FILE) else 0
        if not (FORCE_RETRAIN or ds_mtime > model_mtime):
            print("ℹ️ Model is up-to-date; no retraining needed.")
            return

        print(f"🔁 Auto-retraining IVF model using dataset: {TRAIN_DATASET_PATH}")
        df = pd.read_csv(TRAIN_DATASET_PATH, low_memory=False)
        if "Live birth occurrence" not in df.columns:
            print("❌ Training aborted: 'Live birth occurrence' column missing.")
            return
        features = [f for f in PREDICTION_FEATURES if f in df.columns]
        if len(features) < 5:
            print(f"❌ Training aborted: not enough usable features. Found: {features}")
            return

        df = df.dropna(subset=["Live birth occurrence"])
        if df.empty:
            print("❌ Training aborted: no rows with target.")
            return

        X, y, cat_cols = prepare_data(df, features)
        stratify_arg = y if y.nunique() == 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratify_arg
        )

        # Save splits for inspection
        train_df = X_train.copy()
        train_df["Live birth occurrence"] = y_train.values
        test_df = X_test.copy()
        test_df["Live birth occurrence"] = y_test.values
        train_df.to_csv("train_split.csv", index=False)
        test_df.to_csv("test_split.csv", index=False)
        print("💾 Train/test splits saved as train_split.csv and test_split.csv")

        spw = _calc_scale_pos_weight(y_train)
        best_model = None
        model_type = None

        # CatBoost primary
        if CATBOOST_AVAILABLE and CatBoostClassifier is not None:
            print("🌟 Training CatBoost (Grid search)...")
            base = CatBoostClassifier(
                loss_function="Logloss",
                eval_metric="AUC",
                auto_class_weights="Balanced",
                random_seed=42,
                verbose=False
            )
            param_grid = {"depth": [4, 6], "learning_rate": [0.03, 0.06], "iterations": [300, 600]}
            grid = GridSearchCV(base, param_grid, cv=3, scoring="average_precision", n_jobs=-1, verbose=0)
            grid.fit(X_train, y_train, **({"cat_features": cat_cols} if cat_cols else {}))
            best_model = grid.best_estimator_
            model_type = "catboost"
            print(f"✅ CatBoost best params: {grid.best_params_} | best AP: {grid.best_score_:.4f}")
            
        else:
            # Fallbacks
            if LGBM_AVAILABLE and LGBMClassifier is not None:
                model = LGBMClassifier(n_estimators=800, random_state=42, n_jobs=-1, class_weight="balanced")
                model.fit(X_train, y_train)
                best_model = model
                model_type = "lightgbm"
            elif XGB_AVAILABLE and XGBClassifier is not None:
                model = XGBClassifier(n_estimators=700, random_state=42, n_jobs=-1, scale_pos_weight=spw)
                model.fit(X_train, y_train)
                best_model = model
                model_type = "xgboost"
            else:
                model = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1, class_weight="balanced")
                model.fit(X_train, y_train)
                best_model = model
                model_type = "random_forest"

        # Evaluate
        X_test_eval = X_test
        try:
            if hasattr(best_model, "predict_proba"):
                y_prob = best_model.predict_proba(X_test_eval)[:, 1]
            else:
                y_prob = best_model.decision_function(X_test_eval)
        except Exception:
            y_prob = best_model.predict(X_test_eval).astype(float)

        thresholds = np.linspace(0.3, 0.75, 10)
        best_acc = -1.0
        best_thresh = 0.5
        for t in thresholds:
            preds_t = (y_prob >= t).astype(int)
            acc_t = accuracy_score(y_test, preds_t)
            if acc_t > best_acc:
                best_acc = acc_t
                best_thresh = t

        y_pred = (y_prob >= best_thresh).astype(int)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        try:
            roc_auc = roc_auc_score(y_test, y_prob)
        except Exception:
            roc_auc = float("nan")
        try:
            ap = average_precision_score(y_test, y_prob)
        except Exception:
            ap = float("nan")

        print("\n================= IVF MODEL PERFORMANCE (Holdout 20%) =================")
        print(f"📊 Average Precision (PR AUC): {ap:.4f}")
        print(f"✅ Accuracy                 : {acc*100:.2f}%")
        print(f"🎯 Precision                : {prec*100:.2f}%")
        print(f"📈 Recall                   : {rec*100:.2f}%")
        print(f"⚡ F1-Score                 : {f1*100:.2f}%")
        if not np.isnan(roc_auc):
            print(f"🏆 ROC-AUC                  : {roc_auc*100:.2f}%")
        else:
            print("🏆 ROC-AUC                  : N/A")
        print(f"✅ Accuracy                 : {acc*100:.2f}%")
        st.write(f"✅ Accuracy: {acc*100:.2f}%")

        print("====================================================================\n")

        # Save
        with open(MODEL_FILE, "wb") as f:
            pickle.dump(best_model, f)

        cat_maps = {}
        for c in X.columns:
            if c in cat_cols:
                vals = list(pd.Series(X[c].astype(str)).fillna("N/A").unique())
                cat_maps[c] = vals

        meta = {
            "features": features,
            "cat_features": cat_cols,
            "category_maps": cat_maps,
            "best_threshold": float(best_thresh),
            "model_type": model_type
        }
        with open(METADATA_FILE, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        print(f"✅ Saved model ({model_type}) & metadata.")
    except Exception as e:
        print(f"❌ Auto-retrain failed: {e}")



def train_and_save_all_models():
    """Train and save all available ML models (CatBoost, XGBoost, RandomForest; skip LightGBM due to segfault)"""
    global TRAIN_DATASET_PATH
    from sklearn.preprocessing import LabelEncoder
    
    try:
        if not os.path.exists(TRAIN_DATASET_PATH):
            print("❌ No training dataset found.")
            return

        print(f"📂 Loading dataset: {TRAIN_DATASET_PATH}")
        df = pd.read_csv(TRAIN_DATASET_PATH, low_memory=False)
        
        if "Live birth occurrence" not in df.columns:
            print("❌ 'Live birth occurrence' column missing.")
            return
            
        features = [f for f in PREDICTION_FEATURES if f in df.columns]
        if len(features) < 5:
            print(f"❌ Not enough usable features. Found: {len(features)}")
            return

        df = df.dropna(subset=["Live birth occurrence"])
        if df.empty:
            print("❌ No rows with target.")
            return

        # Prepare data
        X, y, cat_cols = prepare_data(df, features)
        stratify_arg = y if y.nunique() == 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratify_arg
        )
        
        print(f"✅ Data split: {len(X_train)} train, {len(X_test)} test")
        print(f"✅ Categorical columns: {cat_cols}")
        
        spw = _calc_scale_pos_weight(y_train)

        # Create label-encoded versions for non-CatBoost models
        X_train_encoded = X_train.copy()
        X_test_encoded = X_test.copy()
        label_encoders = {}
        
        for col in cat_cols:
            le = LabelEncoder()
            X_train_encoded[col] = le.fit_transform(X_train[col].astype(str))
            X_test_encoded[col] = le.transform(X_test[col].astype(str))
            label_encoders[col] = le
        
        print(f"✅ Encoded {len(cat_cols)} categorical columns for tree-based models\n")

        # Define all models
        models_to_train = []
        
        if CATBOOST_AVAILABLE and CatBoostClassifier is not None:
            models_to_train.append({
                "name": "CatBoost",
                "model": CatBoostClassifier(
                    loss_function="Logloss",
                    eval_metric="AUC",
                    auto_class_weights="Balanced",
                    random_seed=42,
                    verbose=False
                ),
                "use_encoding": False
            })
        
        # Skip LightGBM due to segmentation fault on large datasets
        if LGBM_AVAILABLE and LGBMClassifier is not None:
             models_to_train.append({
                 "name": "LightGBM",
                 "model": LGBMClassifier(
                     n_estimators=800, 
                     random_state=42, 
                     n_jobs=1,  # Use single thread to avoid crashes
                     class_weight="balanced"
                 ),
                 "use_encoding": True
             })
        
        if XGB_AVAILABLE and XGBClassifier is not None:
            models_to_train.append({
                "name": "XGBoost",
                "model": XGBClassifier(
                    n_estimators=700, 
                    random_state=42, 
                    n_jobs=1,  # Use single thread
                    scale_pos_weight=spw,
                    tree_method='hist'  # Use histogram for large datasets
                ),
                "use_encoding": True
            })
        
        models_to_train.append({
            "name": "RandomForest",
            "model": RandomForestClassifier(
                n_estimators=500, 
                random_state=42, 
                n_jobs=1,  # Use single thread
                class_weight="balanced"
            ),
            "use_encoding": True
        })

        print("=" * 60)
        print(f"Training {len(models_to_train)} models...")
        print("=" * 60 + "\n")

        # Train each model
        successful_models = []
        for idx, model_config in enumerate(models_to_train, 1):
            model_name = model_config["name"]
            model = model_config["model"]
            use_encoding = model_config["use_encoding"]
            
            print(f"[{idx}/{len(models_to_train)}] 🔄 Training {model_name}...")
            
            try:
                # Select appropriate data
                if use_encoding:
                    X_train_use = X_train_encoded
                    X_test_use = X_test_encoded
                else:
                    X_train_use = X_train
                    X_test_use = X_test
                
                # Train model
                if model_name == "CatBoost" and cat_cols:
                    cat_features = [X_train.columns.get_loc(c) for c in cat_cols]
                    model.fit(X_train_use, y_train, cat_features=cat_features, verbose=False)
                else:
                    model.fit(X_train_use, y_train)
                
                # Predict
                y_prob = model.predict_proba(X_test_use)[:, 1]
                
                # Find best threshold
                thresholds = np.linspace(0.3, 0.75, 10)
                best_acc = -1.0
                best_thresh = 0.5
                for t in thresholds:
                    preds_t = (y_prob >= t).astype(int)
                    acc_t = accuracy_score(y_test, preds_t)
                    if acc_t > best_acc:
                        best_acc = acc_t
                        best_thresh = t
                
                # Final predictions
                y_pred = (y_prob >= best_thresh).astype(int)
                acc = accuracy_score(y_test, y_pred)
                prec = precision_score(y_test, y_pred, zero_division=0)
                rec = recall_score(y_test, y_pred, zero_division=0)
                f1 = f1_score(y_test, y_pred, zero_division=0)
                roc_auc = roc_auc_score(y_test, y_prob)
                  
                print(f"   ✅ Accuracy:  {acc*100:.2f}%")
                print(f"   ✅ ROC-AUC:   {roc_auc:.4f}")
                print(f"   ✅ Precision: {prec*100:.2f}%")
                print(f"   ✅ Recall:    {rec*100:.2f}%")
                print(f"   ✅ F1-Score:  {f1*100:.2f}%")
                print(f"   ✅ Threshold: {best_thresh:.2f}")
                
                # Save model
                model_file = f"ivf_model_{model_name.lower()}.pkl"
                with open(model_file, "wb") as f:
                    pickle.dump(model, f)
                
                # Save metadata
                meta = {
                    "features": features,
                    "cat_features": cat_cols,
                    "best_threshold": float(best_thresh),
                    "accuracy": float(acc),
                    "roc_auc": float(roc_auc),
                    "precision": float(prec),
                    "recall": float(rec),
                    "f1_score": float(f1),
                    "label_encoders": {k: list(v.classes_) for k, v in label_encoders.items()} if use_encoding else {}
                }
                meta_file = f"{model_name.lower()}_metadata.json"
                with open(meta_file, "w") as f:
                    json.dump(meta, f, indent=2)
                
                print(f"   💾 Saved {model_file}")
                print(f"   💾 Saved {meta_file}\n")
                
                successful_models.append(model_name)
                
            except (MemoryError, SystemError, OSError, Exception) as e:
                print(f"   ❌ Failed: {type(e).__name__}: {str(e)[:100]}\n")

        print("=" * 60)
        print(f"✅ Training complete! Successfully trained {len(successful_models)} model(s):")
        for model in successful_models:
            print(f"   - {model}")
        print("=" * 60 + "\n")
        
    except Exception as e:
        print(f"❌ Fatal error during training: {e}")
        import traceback
        traceback.print_exc()


def train_ivf_model(dataset_path):
    global TRAIN_DATASET_PATH
    TRAIN_DATASET_PATH = dataset_path
    print(f"🚀 Starting training on '{dataset_path}' ...")
    train_or_retrain_model_if_needed()

# CLI training mode
if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "multi":
        dataset_path = sys.argv[2]
        TRAIN_DATASET_PATH = dataset_path
        train_and_save_all_models()
    elif len(sys.argv) > 1 and sys.argv[1] != "multi":
        dataset_path = sys.argv[1]
        TRAIN_DATASET_PATH = dataset_path
        train_or_retrain_model_if_needed()


# ----------------------------
# Streamlit initial config
# ----------------------------
import streamlit as st

st.set_page_config(page_title="IVF-Dashboard", page_icon="🧠", layout="wide")

# Custom CSS for font sizes
st.markdown(
    """
    <style>
    .big-title {
        font-size:50px !important;
        font-weight: bold;
        color: white !important;
    }
    .custom-text {
        font-size:20px !important;
        color: white !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)
# Apply custom classes
st.markdown('<p class="big-title">IVF Dashboard</p>', unsafe_allow_html=True)
st.markdown('<p class="custom-text">Welcome to the dashboard!</p>', unsafe_allow_html=True)
# ----------------------------
# Firebase libs (optional)
# ----------------------------
try:
    import pyrebase
    pyrebase_available = True
except Exception:
    pyrebase_available = False
    pyrebase = None

try:
    import firebase_admin as _firebase_admin
    from firebase_admin import credentials as _credentials, firestore as _firestore, auth as _admin_auth, db as _admin_db
    firebase_admin_available = True
except Exception:
    _firebase_admin = None
    _credentials = None
    _firestore = None
    _admin_auth = None
    _admin_db = None
    firebase_admin_available = False

# init pyrebase auth if available (for email/password client-style)
auth = None
pyrebase_app = None
if pyrebase_available:
    try:
        pyrebase_app = pyrebase.initialize_app(FIREBASE_WEB_CONFIG)
        auth = pyrebase_app.auth()
    except Exception:
        auth = None
        pyrebase_available = False

# Firestore admin init (default app)
firestore_db = None
firebase_admin_fs_app = None
if firebase_admin_available and os.path.exists(FIRESTORE_SERVICE_ACCOUNT):
    try:
        cred = _credentials.Certificate(FIRESTORE_SERVICE_ACCOUNT)
        # Initialize default app for Firestore if not already
        if not _firebase_admin._apps:
            firebase_admin_fs_app = _firebase_admin.initialize_app(cred)
        else:
            # If already initialized, reuse
            firebase_admin_fs_app = _firebase_admin.get_app()
        firestore_db = _firestore.client()  # uses default app
    except Exception:
        firestore_db = None
        firebase_admin_fs_app = None

# RTDB initialization: create a separate "named" app so databaseURL is explicit and never None
def init_rtdb():
    """
    Initialize Firebase Realtime Database
    """
    if not firebase_admin_available:
        return None, None, "Firebase admin not available"
    
    if not os.path.exists(RTDB_SERVICE_ACCOUNT):
        return None, None, "Service account file not found"
    
    try:
        # Use your actual database URL
        RTDB_URL = "https://ivf-dashboard-default-rtdb.firebaseio.com/"
        
        cred = _credentials.Certificate(RTDB_SERVICE_ACCOUNT)
        
        # Initialize with explicit database URL
        app_name = 'rtdb-app'
        try:
            app_instance = _firebase_admin.get_app(app_name)
        except ValueError:
            app_instance = _firebase_admin.initialize_app(cred, {
                'databaseURL': RTDB_URL
            }, name=app_name)
        
        return _admin_db, app_instance, None
        
    except Exception as e:
        return None, None, f"Initialization failed: {str(e)}"



# Initialize Drive service optionally
drive_service = None
def init_drive():
    global drive_service
    try:
        if not os.path.exists(CLIENT_SECRET_FILE):
            return None
        creds = None
        if os.path.exists(TOKEN_PICKLE):
            with open(TOKEN_PICKLE, "rb") as f:
                creds = pickle.load(f)
        if not creds or not getattr(creds, "valid", False):
            from google_auth_oauthlib.flow import InstalledAppFlow
            from google.auth.transport.requests import Request
            if creds and getattr(creds, "expired", False) and getattr(creds, "refresh_token", None):
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(CLIENT_SECRET_FILE, scopes=["https://www.googleapis.com/auth/drive.file"])
                creds = flow.run_local_server(port=0)
            with open(TOKEN_PICKLE, "wb") as f:
                pickle.dump(creds, f)
        from googleapiclient.discovery import build
        drive_service = build("drive", "v3", credentials=creds, cache_discovery=False)
        return drive_service
    except Exception:
        return None

try:
    drive_service = init_drive()
except Exception:
    drive_service = None

# Load model & metadata (optional)
ivf_model = None
ivf_meta = None
if os.path.exists(MODEL_FILE) and os.path.exists(METADATA_FILE):
    try:
        with open(MODEL_FILE, "rb") as f:
            ivf_model = pickle.load(f)
        with open(METADATA_FILE, "r", encoding="utf-8") as f:
            ivf_meta = json.load(f)
    except Exception as e:
        st.warning(f"Could not load model/metadata: {e}")

# ----------------------------
# Helpers: patient lookup, prediction, drive upload
# ----------------------------
def safe_get_patient_doc(pid):
    if firestore_db is None:
        return None, None
    if not pid:
        return None, None
    try:
        doc = firestore_db.collection("patients").document(pid).get()
        if doc.exists:
            return doc.to_dict(), "patients"
    except Exception:
        pass
    for col in ["ivf_dataset", "ivf_dataset_clean", "dataset", "patient_records", "records", "patients"]:
        try:
            q = list(firestore_db.collection(col).where("patient_id", "==", pid).limit(1).stream())
            if q:
                return q[0].to_dict(), col
        except Exception:
            continue
    return None, None

def upload_file_to_drive_bytes(filename, content_bytes, mimetype="application/pdf"):
    if drive_service is None:
        raise RuntimeError("Drive not configured")
    from googleapiclient.http import MediaIoBaseUpload
    media = MediaIoBaseUpload(io.BytesIO(content_bytes), mimetype=mimetype, resumable=False)
    body = {"name": filename, "parents": [DRIVE_FOLDER_ID]}
    created = drive_service.files().create(body=body, media_body=media, fields="id").execute()
    file_id = created.get("id")
    try:
        drive_service.permissions().create(fileId=file_id, body={"type": "anyone", "role": "reader"}).execute()
    except Exception:
        pass
    info = drive_service.files().get(fileId=file_id, fields="id, name, webViewLink, webContentLink").execute()
    return info

def _encode_single_patient_row(patient_data: dict):
    if ivf_meta is None:
        raise ValueError("Model metadata not available.")
    features = ivf_meta.get("features", [])
    cat_maps = ivf_meta.get("category_maps", {})
    cat_features = ivf_meta.get("cat_features", [])
    X = pd.DataFrame(columns=features)
    used = {}
    for f in features:
        raw = patient_data.get(f, None)
        used[f] = raw if raw not in (None, "") else "N/A"
        if f in cat_maps or f in cat_features:
            if raw is None or raw == "" or pd.isna(raw):
                val = "N/A"
            elif isinstance(raw, float) and raw.is_integer():
                val = str(int(raw))
            else:
                val = str(raw)
            if val not in cat_maps.get(f, []):
                val = cat_maps.get(f, [])[0] if cat_maps.get(f) else "N/A"
            X[f] = [val]
        else:
            try:
                X[f] = [float(raw)]
            except Exception:
                if isinstance(raw, str) and raw.strip().lower() in ["yes", "y", "true", "1"]:
                    X[f] = [1.0]
                elif isinstance(raw, str) and raw.strip().lower() in ["no", "n", "false", "0"]:
                    X[f] = [0.0]
                else:
                    X[f] = [0.0]
    return X, used

def predict_patient_with_model(patient_data: dict):
    if ivf_model is None or ivf_meta is None:
        raise ValueError("Model not available.")
    X_row, used = _encode_single_patient_row(patient_data)
    if hasattr(ivf_model, "predict_proba"):
        prob = float(ivf_model.predict_proba(X_row)[0][1]) * 100.0
    else:
        pred = float(ivf_model.predict(X_row)[0])
        prob = pred * 100.0
    return prob, used

# ----------------------------
# Firebase email verification helpers (pyrebase + admin fallback)
# ----------------------------
def _send_verification_pyrebase(email, password):
    if not pyrebase_available or auth is None:
        return False, "Pyrebase not available."
    try:
        user = auth.sign_in_with_email_and_password(email, password)
        id_token = user.get("idToken")
        if not id_token:
            return False, "Could not obtain idToken."
        auth.send_email_verification(id_token)
        return True, "Verification email sent via Pyrebase."
    except Exception as e:
        return False, f"Pyrebase send failed: {e}"

def _generate_admin_verification_link(email):
    if not firebase_admin_available or _admin_auth is None:
        return False, "Firebase admin SDK not configured."
    try:
        link = _admin_auth.generate_email_verification_link(email)
        return True, link
    except Exception as e:
        return False, f"Admin link generation failed: {e}"

def send_verification(email, password):
    if not pyrebase_available or auth is None:
        return False, "Pyrebase not available.", None

    try:
        # Ensure user exists or create one
        try:
            user = auth.create_user_with_email_and_password(email, password)
        except Exception as e:
            print(f"User may already exist: {e}")
            user = auth.sign_in_with_email_and_password(email, password)

        id_token = user.get("idToken")
        if not id_token:
            return False, "Could not obtain idToken.", None

        auth.send_email_verification(id_token)
        return True, "Verification email sent via Pyrebase.", None
    except Exception as e:
        print(f"Pyrebase send failed: {e}")

    # Fallback using admin
    if firebase_admin_available and _admin_auth is not None:
        try:
            link = _admin_auth.generate_email_verification_link(email)
            return True, "Admin verification link generated.", link
        except Exception as e:
            return False, f"Admin link generation failed: {e}", None

    return False, "All verification attempts failed.", None


if "logged_in" not in st.session_state: 
    st.session_state.logged_in = False 
if "user" not in st.session_state: 
    st.session_state.user = None 
if "page" not in st.session_state: 
    st.session_state.page = "Login/Signup" # 👇 add this 
if "first_time" not in st.session_state: 
    st.session_state.first_time = False
# ----------------------------
# Streamlit pages & UI
# ----------------------------
st.markdown("""
<style>
[data-testid="stSidebarNav"] {
    font-size: 22px !important;
}
[data-testid="stSidebar"] .sidebar-content, .css-1d391kg, .css-1v0mbdj, .css-qcqlej {
    font-size: 22px !important;
}
</style>
""", unsafe_allow_html=True)

def available_pages():
    if not st.session_state.get("logged_in", False):
        return ["Login/Signup"]
    user_role = st.session_state.get("user_role")
    if user_role == "doctor":
        # Doctor can see all pages related to patient management and analytics.
        return ["Dashboard",  "Clinical Documentation", "Live Metrics", "Advanced Analytics","Manual Prediction", "Logout"]   
    elif user_role == "patient":
        # A patient's access is restricted to their personal data.
        # Check if the patient has a record.
        uid = st.session_state.get("user_uid")
        if uid and firestore_db:
            patient_doc_ref = firestore_db.collection("patients").document(uid)
            if not patient_doc_ref.get().exists:
                # If no patient record exists, the patient must register first.
                return ["Register Patient", "Logout"]      
        # If the patient has a record, they can access their dashboard and live metrics.& Insights 
        return ["Dashboard", "Live Metrics","Advanced Analytics", "Logout"]  
    # Fallback for unexpected roles
    return ["Login/Signup"]
pages = available_pages()
if st.session_state.page not in pages:
    st.session_state.page = pages[0]
# Sidebar navigation
with st.sidebar:
    st.header("Navigate")
    sel = st.radio("", available_pages(), index=available_pages().index(st.session_state.page))
    st.session_state.page = sel

import streamlit as st
import datetime
#Backend logic for login and signUp page
def backend_login_signup(auth, firestore_db):
    """
    Backend logic for login/signup using Firebase Auth & Firestore.
    Assumes frontend handles inputs and role selection.
    """
    email = st.session_state.get("email")
    password = st.session_state.get("password")
    user_role = st.session_state.get("user_role")

    # --- Login ---
    if st.button("Login Backend"):  # triggered from frontend
        if not email or not password or not user_role:
            st.error("Please select a role and fill all fields.")
            return
        try:
            user = auth.sign_in_with_email_and_password(email, password)
            info = auth.get_account_info(user["idToken"])
            uid = info["users"][0]["localId"]
            verified = info["users"][0].get("emailVerified", False)
            if not verified:
                st.warning("Please verify your email before logging in.")
                return
            # Fetch role from Firestore
            user_doc = firestore_db.collection("users").document(uid).get()
            if user_doc.exists:
                stored_role = user_doc.to_dict().get("role")
                if stored_role != user_role:
                    st.error(f"Role mismatch: Registered as **{stored_role}**, selected **{user_role}**")
                    return
            else:
                st.error("User role not found. Please contact support.")
                return
            st.session_state.logged_in = True
            st.session_state.user = user
            st.session_state.user_uid = uid
            # Redirect based on role
            if user_role == "doctor":
                st.session_state.page = "Dashboard"
            elif user_role == "patient":
                patient_ref = firestore_db.collection("patients").document(uid)
                if not patient_ref.get().exists:
                    st.session_state.first_time = True
                    st.session_state.page = "Register Patient"
                else:
                    st.session_state.first_time = False
                    st.session_state.page = "Dashboard"
            st.success(f"Logged in as {user_role} ({email})")
            st.rerun()
        except Exception as e:
            st.error(f"Login failed: {e}")
    # --- Signup ---
    if st.button("Signup Backend"):  # triggered from frontend
        if not email or not password or not user_role:
            st.error("Please select a role and fill all fields.")
            return
        try:
            created_user = auth.create_user_with_email_and_password(email, password)
            uid = created_user['localId']

            firestore_db.collection("users").document(uid).set({
                "email": email,
                "role": user_role,
                "created_at": datetime.datetime.utcnow().isoformat()
            })
            st.success(f"Signup successful for {user_role} ({email})")
        except Exception as e:
            st.error(f"Signup failed: {e}")
# --- Frontend with your liked CSS ---
import streamlit as st
import datetime
# --- Backend logic ---
import streamlit as st
import datetime

def backend_login_signup(auth, firestore_db, email, password, user_role, action):
    """
    Backend logic for login/signup using Firebase Auth & Firestore.
    action: "login" or "signup"
    """
    if not email or not password or not user_role:
        st.error("Please select a role and fill all fields.")
        return

    try:
        # -------------------------------
        # LOGIN LOGIC
        # -------------------------------
        if action == "login":
            user = auth.sign_in_with_email_and_password(email, password)
            info = auth.get_account_info(user["idToken"])
            uid = info["users"][0]["localId"]
            verified = info["users"][0].get("emailVerified", False)

            if not verified:
                st.warning("Please verify your email before logging in.")
                return

            # Fetch role from Firestore
            user_doc = firestore_db.collection("users").document(uid).get()
            if user_doc.exists:
                stored_role = user_doc.to_dict().get("role")
                if stored_role != user_role:
                    st.error(f"Role mismatch: Registered as **{stored_role}**, selected **{user_role}**")
                    return
            else:
                st.error("User role not found. Please contact support.")
                return

            # Success — set session info
            st.session_state.logged_in = True
            st.session_state.user = user
            st.session_state.user_uid = uid

            # Redirect based on role
            if user_role == "doctor":
                st.session_state.page = "Dashboard"
            elif user_role == "patient":
                patient_ref = firestore_db.collection("patients").document(uid)
                if not patient_ref.get().exists:
                    st.session_state.first_time = True
                    st.session_state.page = "Register Patient"
                else:
                    st.session_state.first_time = False
                    st.session_state.page = "Dashboard"

            st.success(f"Logged in as {user_role} ({email})")
            st.rerun()

        # -------------------------------
        # SIGNUP LOGIC (FIXED SECTION)
        # -------------------------------
        elif action == "signup":
            created_user = auth.create_user_with_email_and_password(email, password)
            uid = created_user["localId"]

            # Store user info in Firestore
            firestore_db.collection("users").document(uid).set({
                "email": email,
                "role": user_role,
                "created_at": datetime.datetime.utcnow().isoformat()
            })

            # ✅ FIXED: Send verification email
            try:
                # Attempt via Pyrebase
                auth.send_email_verification(created_user["idToken"])
                st.success(f"Signup successful for {user_role} ({email})")
                st.info("Verification email sent! Please check your inbox and verify before logging in.")
            except Exception as e:
                st.warning(f"Pyrebase email send failed: {e}")

                # Optional fallback via Firebase Admin SDK (if available)
                try:
                    if 'firebase_admin_available' in globals() and firebase_admin_available and '_admin_auth' in globals() and _admin_auth is not None:
                        link = _admin_auth.generate_email_verification_link(email)
                        st.info(f"Admin-generated verification link: {link}")
                    else:
                        st.error("Verification email could not be sent. Please contact support.")
                except Exception as admin_e:
                    st.error(f"Admin link generation failed: {admin_e}")

    except Exception as e:
        st.error(f"{action.capitalize()} failed: {e}")


# --- Frontend with your liked CSS ---
def page_login_signup(auth, firestore_db):
    # --- Background Image & CSS ---
    background_image_url = (
        "https://png.pngtree.com/thumb_back/fh260/background/20221222/pngtree-baby-in-test-tube-medicine-pregnant-illustration-photo-image_25870964.jpg"
    )

    st.markdown(
        f"""
        <style>
        .stApp {{
            background: url("{background_image_url}") no-repeat center center fixed;
            background-size: cover;
        }}
        .stApp::before {{
            content: "";
            position: fixed;
            top: 0; left: 0; width: 100%; height: 100%;
            background-color: rgba(0,0,0,0.45);
            z-index:0;
        }}
        .block-container {{
            max-width: 450px;
            margin: 60px auto;
            padding-top: 20px;
            padding-bottom: 20px;
        }}
        .login-container {{
            background-color: rgba(255,255,255,0.95);
            padding: 22px 28px;
            border-radius: 14px;
            text-align: center;
            box-shadow: 0 4px 12px rgba(0,0,0,0.2);
        }}
        .login-container input[type="text"], .login-container input[type="password"] {{
            width: 100% !important;
            padding: 8px;
            border-radius: 6px;
            border: 1px solid #ccc;
            text-align: center;
            box-sizing: border-box;
            margin-bottom: 10px;
        }}
        .role-img {{
            width:90px; height:90px; border-radius:50%;
            cursor:pointer; transition: all 0.2s ease-in-out;
        }}


        .role-img:hover {{ transform: scale(1.1); }}
        </style>
        """,
        unsafe_allow_html=True
    )

    # --- Initialize Session State ---
    if "user_role" not in st.session_state:
        st.session_state["user_role"] = None
    if "logged_in" not in st.session_state:
        st.session_state["logged_in"] = False
    if "email" not in st.session_state:
        st.session_state["email"] = ""
    if "password" not in st.session_state:
        st.session_state["password"] = ""

    # --- Login Container ---
    st.markdown('<div class="login-container">', unsafe_allow_html=True)
    st.markdown("<h3 style='margin-bottom:15px;'></h3>", unsafe_allow_html=True)

    # --- Role Selector ---
    doctor_img = "https://imgproxy.attic.sh/insecure/f:webp/q:90/w:384/plain/https://attic.sh/wg11mbnwas35acj8scc6eqk7qr2s"
    patient_img = "https://imgproxy.attic.sh/insecure/f:webp/q:90/w:384/plain/https://attic.sh/oyss1zpkps158p21bf9q7qzd3812"

    col1, col2 = st.columns(2)
    with col1:
        doc_border = "3px solid #007bff" if st.session_state["user_role"] == "doctor" else "3px solid transparent"
        if st.button("Doctor", key="btn_doctor"):
            st.session_state["user_role"] = "doctor"
        st.markdown(f'<img src="{doctor_img}" class="role-img" style="border:{doc_border}">', unsafe_allow_html=True)

    with col2:
        pat_border = "3px solid #007bff" if st.session_state["user_role"] == "patient" else "3px solid transparent"
        if st.button("Patient", key="btn_patient"):
            st.session_state["user_role"] = "patient"
        st.markdown(f'<img src="{patient_img}" class="role-img" style="border:{pat_border}">', unsafe_allow_html=True)

    sel = st.session_state.get("user_role") or "None"
    st.markdown(f"<div style='margin:8px 0;color:#333;'>Selected role: <strong>{sel}</strong></div>", unsafe_allow_html=True)

    # --- Inputs ---
    st.session_state["email"] = st.text_input("Email", value=st.session_state["email"], placeholder="Enter your email")
    st.session_state["password"] = st.text_input("Password", type="password", value=st.session_state["password"], placeholder="Enter password")

    # --- Buttons Row ---
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Login", key="login_btn"):
            backend_login_signup(auth, firestore_db, st.session_state["email"], st.session_state["password"], st.session_state["user_role"], "login")

    with col2:
        if st.button("Signup", key="signup_btn"):
            backend_login_signup(auth, firestore_db, st.session_state["email"], st.session_state["password"], st.session_state["user_role"], "signup")

    st.markdown('</div>', unsafe_allow_html=True)

import streamlit as st
import datetime
import requests

# --- DASHBOARD PAGE ---
def page_dashboard():
    page_bg_img = '''
    <style>
        .stApp {
            background-image: url("https://t3.ftcdn.net/jpg/05/25/32/62/360_F_525326232_oumPYOCCANPYXc9K8AanY2YkOxx1360p.jpg");
            background-size: cover;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }

        /* Make all column text bigger and bold */
        .stMarkdown p, .stMarkdown div, .stMarkdown span {
            font-size: 40px !important;
            font-weight: 700 !important;
            color: #000000 !important;
 /* White text for dark background */
        }

        /* Style headers */
        h1, h2, h3, h4, h5, h6 {
            font-weight: 800 !important;
            color: #000000 !important;
        }

        /* Streamlit info boxes */
        .stAlert {
            font-size: 18px !important;
        }

        /* Make button text slightly bolder */
        button[kind="primary"] div[data-testid="stMarkdownContainer"] p {
            font-weight: 700 !important;
            font-size: 20px !important;
        }
    </style>
    '''
    st.markdown(page_bg_img, unsafe_allow_html=True)
    st.header("Dashboard")

    if not st.session_state.get("logged_in", False):
        st.warning("Please log in.")
        return

    pid = None
    user_role = st.session_state.get("user_role")

    # Logic to determine which patient to display based on user role
    if user_role == "doctor":
        st.subheader("Patient Lookup")
        pid = st.text_input("Enter Patient ID")

    elif user_role == "patient":
        st.subheader("Your Personal Dashboard")
        pid = st.session_state.get("user_uid")
        st.info(f"Viewing dashboard for Patient ID: {pid}")
        if not pid:
            st.warning("Could not retrieve your patient ID. Please log in again.")
            return
    else:
        st.warning("Invalid user role.")
        return

    # --- Data Fetching and Display ---
    pdata, src = safe_get_patient_doc(pid)

    if not pdata:
        st.warning("No patient record found or an error occurred.")
        return

    # --- Refresh Button ---
    if st.button("Refresh Patient Data"):
        pdata, src = safe_get_patient_doc(pid)
        st.success("Patient data refreshed!")

    st.subheader(f"Patient Record (source: {src})")

    # --- Reports Section ---
    if firestore_db is not None:
        st.subheader("Reports")
        try:
            q = firestore_db.collection("reports").where("patient_id", "==", pid).stream()
            found = False
            for doc in q:
                found = True
                info = doc.to_dict()
                st.write(f"**{info.get('file_name')}** — {info.get('uploaded_at')}")
                colv, cold = st.columns([1, 1])
                with colv:
                    view_link = info.get("webViewLink") or info.get("file_url")
                    if view_link:
                        st.markdown(f"[View]({view_link})", unsafe_allow_html=True)
                    else:
                        st.write("No view link.")
                with cold:
                    download_link = info.get("webContentLink") or info.get("file_url")
                    if download_link:
                        try:
                            resp = requests.get(download_link, timeout=10)
                            st.download_button("Download", resp.content, file_name=info.get("file_name"), mime="application/pdf")
                        except Exception:
                            st.write("Download unavailable.")
            if not found:
                st.info("No reports found.")
        except Exception as e:
            st.error(f"Error fetching reports: {e}")

    st.markdown("---")

    # --- Patient Medical History ---
    st.subheader("Patient Medical History")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if pdata.get("Gender") is not None:
            st.write(f"**Gender:** {pdata.get('Gender')}")
        if pdata.get("Age") is not None:
            st.write(f"**Age:** {pdata.get('Age')}")
        if pdata.get("BMI Category") is not None:
            st.write(f"**BMI Category:** {pdata.get('BMI Category')}")
        if pdata.get("Sleep Disorder") is not None:
            st.write(f"**Sleep Disorder:** {pdata.get('Sleep Disorder')}")

    with col2:
        if pdata.get("Total number of previous IVF cycles") is not None:
            st.write(f"**Previous IVF Cycles:** {pdata.get('Total number of previous IVF cycles')}")
        if pdata.get("Total number of previous DI cycles") is not None:
            st.write(f"**Previous DI Cycles:** {pdata.get('Total number of previous DI cycles')}")
        if pdata.get("Total number of previous pregnancies - IVF and DI") is not None:
            st.write(f"**Previous Pregnancies:** {pdata.get('Total number of previous pregnancies - IVF and DI')}")
        if pdata.get("Total number of previous live births - IVF or DI") is not None:
            st.write(f"**Live Births:** {pdata.get('Total number of previous live births - IVF or DI')}")

    with col3:
        if pdata.get("Causes of infertility - tubal disease") is not None:
            st.write(f"**Tubal disease:** {pdata.get('Causes of infertility - tubal disease')}")
        if pdata.get("Causes of infertility - ovulatory disorder") is not None:
            st.write(f"**Ovulatory disorder:** {pdata.get('Causes of infertility - ovulatory disorder')}")
        if pdata.get("Causes of infertility - male factor") is not None:
            st.write(f"**Male factor:** {pdata.get('Causes of infertility - male factor')}")
        if pdata.get("Causes of infertility - endometriosis") is not None:
            st.write(f"**Endometriosis:** {pdata.get('Causes of infertility - endometriosis')}")

    with col4:
        if pdata.get("Specific treatment type") is not None:
            st.write(f"**Treatment Type:** {pdata.get('Specific treatment type')}")
        if pdata.get("Total embryos created") is not None:
            st.write(f"**Total embryos created:** {pdata.get('Total embryos created')}")
        if pdata.get("Egg source") is not None:
            st.write(f"**Egg source:** {pdata.get('Egg source')}")
        if pdata.get("Sperm source") is not None:
            st.write(f"**Sperm source:** {pdata.get('Sperm source')}")

# --- Upload Reports ---
def page_upload_reports():
    page_bg_img = '''
    <style>
        .stApp {
            background-image: url("https://st3.depositphotos.com/16122460/36330/i/450/depositphotos_363303980-stock-photo-little-babies-test-tubes-color.jpg");
            background-size: cover;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }

        /* Make upload text and buttons consistent with dashboard */
        .stMarkdown p, .stMarkdown div, .stMarkdown span {
            font-size: 40px !important;
            font-weight: 700 !important;
            color: #ffffff !important;
        }

        h1, h2, h3, h4 {
            font-weight: 800 !important;
            color: #ffffff !important;
        }
    </style>
    '''
    st.markdown(page_bg_img, unsafe_allow_html=True)
    st.header("Upload Reports")

    if not st.session_state.logged_in:
        st.warning("Please log in.")
        return

    if drive_service is None:
        st.info("Google Drive integration not configured. Upload unavailable.")
        return

    pid = st.text_input("Patient ID for reports")
    pdfs = st.file_uploader("Choose PDF files", accept_multiple_files=True, type=["pdf"])

    if st.button("Upload selected PDFs"):
        if not pid:
            st.warning("Enter patient ID.")
        elif not pdfs:
            st.warning("Select files first.")
        else:
            successes, fails = 0, []
            for f in pdfs:
                try:
                    if drive_service is None:
                        raise RuntimeError("Drive not configured.")
                    info = upload_file_to_drive_bytes(f.name, f.getvalue(), mimetype="application/pdf")
                    if firestore_db is not None:
                        firestore_db.collection("reports").add({
                            "patient_id": pid,
                            "file_name": f.name,
                            "file_id": info.get("id"),
                            "webViewLink": info.get("webViewLink"),
                            "webContentLink": info.get("webContentLink"),
                            "uploaded_at": datetime.datetime.utcnow().isoformat()
                        })
                    successes += 1
                except Exception as e:
                    fails.append(str(e))

            if fails:
                st.error(f"Uploaded {successes}, failed {len(fails)}: {fails}")
            else:
                st.success(f"Uploaded {successes} files successfully.")

# --- Realtime Dashboard (RTDB) ---
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import time
import os
from openai import OpenAI

# Initialize your RTDB outside this function globally
rtdb_module, rtdb_app, init_err = init_rtdb()
if rtdb_module is None:
    st.warning(f"Realtime database not configured: {init_err}")

def calculate_stress_from_hr_temp_scaled(hr, temp):
    """
    Returns stress level from 0–10 based on HR and Temperature.
    - Normal HR: 60–100 BPM
    - Normal Temp: 97–100°F
    - Stress increases if HR or Temp deviate from normal.
    """
    # Normalize heart rate deviation
    hr_norm = max(0, min((hr - 60) / (160 - 60), 1))  # 0 if 60, 1 if 160+
    
    # Normalize temperature deviation
    temp_norm = max(0, min((temp - 97) / (110 - 97), 1))  # 0 if 97, 1 if 110+
    
    # Combine both
    stress = (hr_norm + temp_norm) / 2 * 10  # Scale 0–10
    
    return round(stress, 2)

def categorize_stress_level(stress_score):
    if stress_score >= 7:
        return "High Stress"
    elif stress_score >= 4:
        return "Moderate Stress"
    else:
        return "Low Stress"
def get_openai_suggestions_with_categories(stress, heart_rate, temperature):
    stress_category = categorize_stress_level(stress)
    suggestions = [f"Stress Level: **{stress_category}** ({stress:.2f}/10)."]
    # Heart rate suggestions
    if heart_rate > 100:
        suggestions.append("Your heart rate is high. Consider relaxation or consult a healthcare professional if needed.")
    elif heart_rate < 60:
        suggestions.append("Your heart rate is low. Ensure you are rested and hydrated.")
    # Temperature suggestions
    if temperature > 37.5:
        suggestions.append("You have elevated body temperature. Monitor for fever.")
    elif temperature < 36.0:
        suggestions.append("Low body temperature detected. Keep warm and consult a physician if unwell.")
    prompt = (
        f"The patient has {stress_category} with a stress score of {stress:.2f}/10, "
        f"heart rate {heart_rate} bpm, and temperature {temperature} Celsius. "
        f"Provide 3 concise health and wellness suggestions."
    )
    OPENAI_KEY = os.getenv("OPENAI_API_KEY")
    if not OPENAI_KEY:
        suggestions.append("OpenAI API key not configured, AI suggestions not available.")
        return "\n\n".join(suggestions)
    try:
        client = OpenAI(api_key=OPENAI_KEY)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=150,
            temperature=0.7
        )
        ai_suggestions = response.choices[0].message.content.strip()
        suggestions.append("AI Suggestions:\n" + ai_suggestions)
    except Exception as e:
        suggestions.append(f"OpenAI API call failed: {e}")
    return "\n\n".join(suggestions)

#Real Time Data From Sensor
import time
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from openai import OpenAI

# Initialize OpenAI client
client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

def page_realtime_dashboard():
    st.header("⏱ Realtime Wearable Dashboard")
    st.write("Live health data from wearable sensors")

    # Check if RTDB is configured
    if rtdb_module is None:
        st.warning(f"Realtime database not configured: {init_err}")
        return

    try:
        # ✅ Fetch from "health_data" instead of "patients"
        ref = rtdb_module.reference("health_data", app=rtdb_app)
        data = ref.get()

        if not data:
            st.warning("No data found yet in 'health_data'.")
            return

        hr = data.get("hr")
        temp = data.get("temperature")

        if hr is None or temp is None:
            st.warning("Missing 'hr' or 'temperature' in 'health_data'.")
            return

        # Create DataFrame for visualization
        df = pd.DataFrame([{
            "patient_id": "Current",
            "heart_beat": hr,
            "temp": temp
        }])

        # 💓 Heart Rate Gauge
        st.subheader("💓 Live Heart Rate")
        fig_hr = go.Figure(go.Indicator(
            mode="gauge+number",
            value=hr,
            title={'text': "Heart Rate (BPM)"},
            gauge={
                'axis': {'range': [40, 160]},
                'bar': {'color': "red" if hr < 60 or hr > 100 else "green"},
                'steps': [
                    {'range': [40, 60], 'color': "yellow"},
                    {'range': [60, 100], 'color': "green"},
                    {'range': [100, 160], 'color': "yellow"}
                ]
            }
        ))
        st.plotly_chart(fig_hr, use_container_width=True)
        # 🌡️ Temperature Bar (for history or clarity)
        st.subheader("🌡️ Body Temperature")
        fig_bar = go.Figure(go.Bar(
            x=["Current Reading"],
            y=[temp],
            text=[f"{temp:.1f}°F"],
            textposition='auto',
            marker=dict(
                color=[temp],
                colorscale='RdYlBu_r',
                showscale=True,
                colorbar=dict(title="Temperature (°F)")
            )
        ))
        fig_bar.update_layout(
            template="plotly_dark",
            title="Current Temperature Reading",
            title_x=0.5,
            yaxis_title="Temperature (°F)",
            height=400
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # 😰 Stress Calculation
        st.subheader("😰 Stress Level")
        stress = calculate_stress_from_hr_temp_scaled(hr, temp)
        df["calculated_stress"] = [stress]

        # Gauge for Stress
        fig_stress=go.Figure(go.Indicator(
            mode="gauge+number",
            value=stress,
            title={'text': "Calculated Stress Level (0–10)"},
            gauge={
                'axis': {'range': [0, 10]},
                'bar': {'color': "blue"},
                'steps': [
                    {'range': [0, 3], 'color': "green"},
                    {'range': [3, 6], 'color': "yellow"},
                    {'range': [6, 10], 'color': "red"}
                ]
            },
        ))

        fig_stress.update_layout(
            template="plotly_dark",
            height=400,
            title="😰 Stress Visualization",
            title_x=0.5,          
        )

        st.plotly_chart(fig_stress, use_container_width=True)
        # 🤖 AI Insights
        try:
            prompt = f"""
            Analyze the following real-time data from a wearable health device:
            - Heart Rate: {hr} BPM
            - Body Temperature: {temp} °F
            - Calculated Stress: {stress:.2f}

            Provide 3 short bullet points describing:
            1. The user's current physiological state.
            2. Possible causes or health implications.
            3. Recommendations or next steps.
            """
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}]
            )
            ai_text = response.choices[0].message.content
            st.markdown("### 🤖 AI Insights")
            st.markdown(ai_text)
        except Exception as e:
            st.warning(f"AI insights unavailable: {e}")

        # 🧾 Raw Data View
        with st.expander("🧾 View Raw Data Table"):
            st.dataframe(df)

        # 🔄 Auto refresh every 10 seconds
        st.caption("Data refreshes automatically every 10 seconds.")
        time.sleep(10)
        st.rerun()
    except Exception as e:
        st.error(f"Could not load data: {e}")
        st.info("Please check your Firebase RTDB configuration.")
        
def enrich_insights_with_links(insight_text: str) -> str:
    """Turn raw AI insights into actionable suggestions with links."""
    resources = {
        "yoga": "https://www.youtube.com/watch?v=v7AYKMP6rOE",
        "meditation": "https://www.youtube.com/watch?v=inpok4MKVLM",
        "exercise": "https://www.youtube.com/watch?v=ml6cT4AZdqI",
        "diet": "https://www.healthline.com/nutrition/healthy-eating-tips",
        "sleep": "https://www.sleepfoundation.org/how-sleep-works/how-to-sleep-better",
        "stress": "https://www.youtube.com/watch?v=ZToicYcHIOU"
    }
    enriched = insight_text
    for keyword, link in resources.items():
        if keyword.lower() in insight_text.lower():
            enriched += f"\n👉 [Here’s a helpful {keyword} resource]({link})"
    return enriched

import os
import io
import json
import pickle
import requests
import pdfplumber
import re
import streamlit as st
import firebase_admin
from firebase_admin import credentials, firestore
# ------------------------------
# FIREBASE INITIALIZATION
# ------------------------------
if not firebase_admin._apps:
    cred = credentials.Certificate("/Users/apple/Desktop/uu/web/service_account.json")
    firebase_admin.initialize_app(cred)
firestore_db = firestore.client()
# ------------------------------
# LOAD IVF MODEL & METADATA
# ------------------------------
MODEL_FILE = "ivf_model.pkl"
METADATA_FILE = "model_metadata.json"
ivf_model, ivf_meta = None, None
if os.path.exists(MODEL_FILE):
    with open(MODEL_FILE, "rb") as f:
        ivf_model = pickle.load(f)
if os.path.exists(METADATA_FILE):
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        ivf_meta = json.load(f)
# ------------------------------
# HELPER FUNCTIONS
# ------------------------------
def fetch_all_patient_pdfs_text(patient_id):
    """Fetch all PDFs for patient from Firestore and extract text."""
    texts = []
    try:
        q = firestore_db.collection("reports") \
            .where("patient_id", "==", patient_id) \
            .order_by("uploaded_at", direction="DESCENDING").stream()
        for doc in q:
            info = doc.to_dict()
            pdf_url = info.get("webContentLink") or info.get("file_url")
            if pdf_url:
                resp = requests.get(pdf_url, timeout=20)
                resp.raise_for_status()
                with pdfplumber.open(io.BytesIO(resp.content)) as pdf:
                    text = ""
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text + "\n"
                    texts.append(text)
    except Exception as e:
        st.error(f"Could not fetch or parse PDFs: {e}")
    return texts
def safe_int(value, default=0):
    try: return int(float(value))
    except: return default
def safe_float(value, default=0.0):
    try: return float(value)
    except: return default
def parse_patient_data_from_text(text):
    """Parse PDF text into ML model features."""
    data = {}
    data["Gender"] = re.search(r"Gender:\s*(Male|Female)", text, re.I).group(1).capitalize() if re.search(r"Gender:\s*(Male|Female)", text, re.I) else "Female"
    data["Age"] = safe_int(re.search(r"Age:\s*(\d+)", text).group(1)) if re.search(r"Age:\s*(\d+)", text) else 30
    data["BMI Category"] = re.search(r"BMI Category:\s*(\w+)", text).group(1) if re.search(r"BMI Category:\s*(\w+)", text) else "Normal"
    data["Sleep Disorder"] = re.search(r"Sleep Disorder:\s*(Yes|No|N/A)", text, re.I).group(1).capitalize() if re.search(r"Sleep Disorder:\s*(Yes|No|N/A)", text, re.I) else "N/A"
    data["Stress Level"] = safe_int(re.search(r"Stress Level:\s*(\d+)", text).group(1)) if re.search(r"Stress Level:\s*(\d+)", text) else 5
    # Add more fields as needed
    return data
def merge_patient_data(history, pdf_data_list):
    """Merge Firestore history with all PDFs data. PDFs overwrite history."""
    combined = history.copy()
    for pdf_data in pdf_data_list:
        combined.update(pdf_data)
    return combined
def prepare_model_input(data):
    """Ensure all required model features exist and types match."""
    model_input = {}
    for key in ivf_meta.get("features", []):
        val = data.get(key)
        if isinstance(val, str) and val.lower() in ["male", "female"]:
            model_input[key] = val
        elif isinstance(val, (int, float)):
            model_input[key] = val
        else:
            model_input[key] = 0  # default for missing numeric
    return model_input
def predict_patient_with_model(data):
    """Run prediction using loaded IVF model."""
    if ivf_model is None: raise ValueError("Model not loaded")
    model_input = prepare_model_input(data)
    prob = ivf_model.predict_proba([list(model_input.values())])[0][1] * 100
    return prob, model_input


import re
import pickle
import json
import pandas as pd
import os
import streamlit as st
from openai import OpenAI

# -------------------------------
# ✅ Validate & Mark Links
# -------------------------------
def validate_and_mark_links(text: str) -> str:
    pattern = r'\[(.*?)\]\((.*?)\)'
    trusted_domains = ["youtube.com", "youtu.be"]

    def replacer(match):
        link_text = match.group(1)
        url = match.group(2)
        if any(domain in url for domain in trusted_domains):
            return match.group(0)
        else:
            return f"{link_text} ([link source not verified]({url}))"
    return re.sub(pattern, replacer, text)

# -------------------------------
# 🌐 Enrich Insights with VERIFIED IVF YouTube Links
# -------------------------------
def enrich_insights_with_links(insight_text: str) -> str:
    ivf_resources = {
        "ivf yoga": "https://www.youtube.com/watch?v=tu0EzBe2tX4",  # Yoga after embryo transfer
        "fertility yoga": "https://www.youtube.com/watch?v=IejUk7v0yUo",  # IVF stim phase yoga
        "yoga for fertility": "https://www.youtube.com/watch?v=D-sHZAiSEx4",  # 5-min fertility yoga
        "fertility diet": "https://www.youtube.com/watch?v=uJvPSrp6hi8",  # Fertility diet explained
        "nutrition": "https://www.youtube.com/watch?v=Lxwv0VLZyEk",  # Fertility nutrition
        "diet": "https://www.youtube.com/watch?v=EPl0HqiQqRE",  # Foods that harm fertility
        "stress": "https://www.youtube.com/watch?v=ZToicYcHIOU",  # Mindfulness for stress
        "meditation": "https://www.youtube.com/watch?v=inpok4MKVLM",  # Guided meditation
        "sleep": "https://www.youtube.com/watch?v=8u5Yv3lJ8qE",  # Yoga Nidra for sleep
        "exercise": "https://www.youtube.com/watch?v=ml6cT4AZdqI",  # 20-min workout
        "emotional support": "https://www.youtube.com/watch?v=O2Q5y9U3sQE",  # Emotional well-being
        "male fertility": "https://www.youtube.com/watch?v=Pa86F4KjSCo"  # Foods to improve sperm
    }

    enriched = insight_text
    for keyword, link in ivf_resources.items():
        if keyword.lower() in insight_text.lower():
            enriched += f"\n\n👉 [Helpful {keyword.title()} Video]({link})"
    return enriched

# -------------------------------
# 🎨 Styling
# -------------------------------



# -------------------------------
# Data Preprocessing Helpers
# -------------------------------
def preprocess_input(input_data: dict, features: list) -> list:
    cycle_type_map = {"fresh": 1, "frozen": 0}
    previous_ivf_map = {"yes": 1, "no": 0}

    processed = []
    for f in features:
        val = input_data.get(f, None)
        if val is None:
            processed.append(0)
        elif f == "cycle_type":
            processed.append(cycle_type_map.get(str(val).lower(), 0))
        elif f == "previous_ivf":
            processed.append(previous_ivf_map.get(str(val).lower(), 0))
        else:
            try:
                processed.append(float(val))
            except Exception:
                processed.append(0)
    return processed

# -------------------------------
# 🤖 Predict IVF Success (from model)
import os
import json
import pickle
import pandas as pd
import streamlit as st
from openai import OpenAI
import firebase_admin
from firebase_admin import credentials, firestore

# -------------------------------
# 🎨 Page Styling
# -------------------------------
def add_page_styling():
    page_bg_img = '''
    <style>
    .stApp {
        background-image: url("https://st4.depositphotos.com/20252864/22298/i/450/depositphotos_222984278-stock-photo-soft-cloudy-gradient-pastel-abstract.jpg");
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }

    .stMarkdown p, .stMarkdown div, .stMarkdown span {
        font-size: 30px !important;
        font-weight: 700 !important;
        color: #000000 !important;
    }

    .ai-insight p, .ai-insight div, .ai-insight span {
        font-size: 35px !important;
        font-weight: 700 !important;
        color: #000000 !important;
        line-height: 1.6em;
    }

    h1, h2, h3, h4, h5, h6 {
        color: #000000 !important;
        font-weight: 800 !important;
    }

    div.stButton > button:first-child {
        background-color: #ffffff !important;
        color: #000000 !important;
        border: 2px solid #000000 !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        font-size: 18px !important;
        padding: 0.6em 1.2em !important;
        transition: 0.3s ease;
    }

    div.stButton > button:first-child:hover {
        background-color: #000000 !important;
        color: #ffffff !important;
        border: 2px solid #000000 !important;
    }

    input, textarea {
        background-color: #ffffff !important;
        color: #000000 !important;
        border: 2px solid #000000 !important;
        border-radius: 10px !important;
        font-size: 18px !important;
        font-weight: 600 !important;
    }

    label {
        color: #000000 !important;
        font-weight: 700 !important;
        font-size: 20px !important;
    }
    </style>
    '''
    st.markdown(page_bg_img, unsafe_allow_html=True)


# -------------------------------
# 🔥 Firestore Initialization
# -------------------------------

def init_firestore():
    """Initialize Firestore only once and return the client."""
    if not firebase_admin._apps:
        cred_path = os.getenv("FIRESTORE_SERVICE_ACCOUNT", "service_account.json")

        if not os.path.exists(cred_path):
            st.error(f"❌ Firestore service account file not found at: {cred_path}")
            return None

        try:
            cred = credentials.Certificate(cred_path)
            firebase_admin.initialize_app(cred)
            st.success("✅ Firestore initialized successfully.")
        except Exception as e:
            st.error(f"❌ Failed to initialize Firestore: {e}")
            return None

    return firestore.client()
# -------------------------------
# 🧠 Prediction Helper
# -------------------------------
import os
import json
import pickle
import pandas as pd
import streamlit as st
from openai import OpenAI

# ----------------------------
# 🔮 IVF Prediction Function
# ----------------------------
def predict_patient_with_model_debug(input_data: dict):
    """Runs IVF success prediction using the local trained model."""
    try:
        with open("ivf_model.pkl", "rb") as f:
            model = pickle.load(f)

        with open("model_metadata.json", "r", encoding="utf-8") as f:
            meta = json.load(f)

        features = meta.get("features", [])
        cat_features = meta.get("cat_features", [])

        X = pd.DataFrame([input_data])
        X = X[features]

        # Convert categorical features
        for col in cat_features:
            if col in X.columns:
                X[col] = X[col].astype(str)
                X[col] = X[col].replace({
                    '0': 'N', '0.0': 'N', 'False': 'N',
                    '1': 'Y', '1.0': 'Y', 'True': 'Y',
                })

        # Convert numeric features
        numeric_cols = [c for c in features if c not in cat_features]
        for col in numeric_cols:
            if col in X.columns:
                X[col] = pd.to_numeric(X[col], errors='coerce').fillna(-999)

        prob_full = model.predict_proba(X)[0]
        prob = float(prob_full[1] * 100)
        return prob, input_data

    except Exception as e:
        st.error(f"❌ Prediction error: {e}")
        return None, None


# -------------------------------
# 🧬 Streamlit Page — AI Insights
# -------------------------------
def page_ai_insights():
    add_page_styling()
    st.header("🧬 AI Insights — IVF Success Prediction & Suggestions")

    # -------------------
    # 🔐 Get user role from login session
    # -------------------
    user_role = st.session_state.get("user_role", "").strip().lower()
    if not user_role:
        st.error("❌ User role not found. Please log in again.")
        st.stop()

    st.caption(f"🧩 Active role detected: `{user_role}`")

    # -------------------
    # 🔥 Fetch patient data from Firestore
    # -------------------
    try:
        firestore_db = init_firestore()
    except Exception as e:
        st.error(f"❌ Firestore initialization failed: {e}")
        st.stop()

    pid = st.text_input("Enter Patient ID for insights:")
    if not pid:
        st.info("Please enter a Patient ID.")
        st.stop()

    if not st.button("Fetch Patient Data"):
        st.stop()

    try:
        doc_ref = firestore_db.collection("patients").document(pid)
        patient_doc = doc_ref.get()
        if not patient_doc.exists:
            st.error(f"❌ Patient ID '{pid}' not found in Firestore.")
            st.stop()

        patient_data = patient_doc.to_dict()
        st.success(f"✅ Patient data loaded for ID: {pid}")

        with st.expander("📋 View Raw Patient Data"):
            st.json(patient_data)

    except Exception as e:
        st.error(f"❌ Error fetching patient data: {e}")
        st.stop()

    # -------------------
    # 🧮 Prepare model input
    # -------------------
    combined_data = {
        "Gender": patient_data.get("Gender", "Unknown"),
        "Age": int(patient_data.get("Age", 0)),
        "Partner Age": int(patient_data.get("Partner Age", 0)),
        "Sleep Duration": float(patient_data.get("Sleep Duration", 7)),
        "Physical Activity Level": int(patient_data.get("Physical Activity Level", 50)),
        "Stress Level": int(patient_data.get("Stress Level", 5)),
        "Blood Pressure": patient_data.get("Blood Pressure", "120/80"),
        "BMI Category": patient_data.get("BMI Category", "Normal"),
        "Heart Rate": int(patient_data.get("Heart Rate", 70)),
        "Daily Steps": int(patient_data.get("Daily Steps", 5000)),
        "Sleep Disorder": patient_data.get("Sleep Disorder", "None"),
        "Total number of previous IVF cycles": int(patient_data.get("Total number of previous IVF cycles", 0)),
        "Total number of previous DI cycles": int(patient_data.get("Total number of previous DI cycles", 0)),
        "Total number of previous pregnancies - IVF and DI": int(patient_data.get("Total number of previous pregnancies - IVF and DI", 0)),
        "Total number of previous live births - IVF or DI": int(patient_data.get("Total number of previous live births - IVF or DI", 0)),
        "Causes of infertility - tubal disease": patient_data.get("Causes of infertility - tubal disease", "N"),
        "Causes of infertility - ovulatory disorder": patient_data.get("Causes of infertility - ovulatory disorder", "N"),
        "Causes of infertility - male factor": patient_data.get("Causes of infertility - male factor", "N"),
        "Causes of infertility - endometriosis": patient_data.get("Causes of infertility - endometriosis", "N"),
        "Type of treatment - IVF or DI": patient_data.get("Type of treatment - IVF or DI", "IVF"),
        "Elective single embryo transfer": patient_data.get("Elective single embryo transfer", "N"),
        "Egg source": patient_data.get("Egg source", "Patient"),
        "Sperm source": patient_data.get("Sperm source", "Partner"),
        "Fresh cycle": patient_data.get("Fresh cycle", "Y"),
        "Frozen cycle": patient_data.get("Frozen cycle", "N"),
        "Total embryos created": int(patient_data.get("Total embryos created", 5)),
        "Embryos transferred": int(patient_data.get("Embryos transferred", 2)),
        "Specific treatment type": int(patient_data.get("Specific treatment type", 2)),
    }

    # -------------------
    # 📊 Prediction (Doctor only)
    # -------------------
    prob = None
    used_features = combined_data

    if user_role == "doctor":
        st.subheader("📊 IVF Success Prediction")
        prob, used_features = predict_patient_with_model_debug(combined_data)
        if prob is not None:
            st.markdown(
                f"<h2 style='color:black; font-weight:900;'>Predicted IVF Success Probability: {prob:.1f}%</h2>",
                unsafe_allow_html=True
            )
            if prob >= 70:
                st.success(f"🌟 Very promising outlook ({prob:.1f}%).")
            elif prob >= 40:
                st.info(f"Moderate chance of success ({prob:.1f}%).")
            else:
                st.warning(f"⚠️ Low predicted probability ({prob:.1f}%).")
        else:
            st.error("Prediction failed. Please check model or input data.")


    # -------------------
    # 🧠 AI Insights (for all users)
    # -------------------
    OPENAI_KEY = os.getenv("OPENAI_API_KEY", "")
    if not OPENAI_KEY:
        st.warning("⚠️ OpenAI API key not found; skipping AI insights.")
        st.stop()

    client = OpenAI(api_key=OPENAI_KEY)

    if user_role == "doctor":
        prompt = (
            "You are an IVF clinical assistant.\n"
            f"Patient features: {json.dumps(used_features)}\n"
            f"Predicted IVF success probability: {prob if prob else 'N/A'}%.\n"
            "Summarize key influencing factors, positives, and limitations. "
            "Suggest 3 supportive lifestyle actions with credible markdown links (Mayo Clinic, NHS, CoFertility)."
        )
    else:
        prompt = (
            "You are a caring IVF health coach.\n"
            f"Patient features: {json.dumps(used_features)}\n"
            "Provide gentle lifestyle advice for IVF success. "
            "Include 3 realistic, science-backed suggestions with links to reputable sources (Mayo Clinic, Yoga Journal, Mindful.org)."
        )

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.8,
            max_tokens=400
        )
        insight_text = resp.choices[0].message.content
        st.subheader("🧠 AI-Generated Insights")
        st.markdown(f'<div class="ai-insight">{insight_text}</div>', unsafe_allow_html=True)
        st.caption("All information provided is educational and not diagnostic.")

    except Exception as e:
        st.error(f"❌ OpenAI request failed: {e}")







def page_register_patient():
    # Background image CSS
    page_bg_img = '''
    <style>
        .stApp {
            background-image: url("https://img.freepik.com/premium-photo/print-minimalist-3d-rendering-blue-purple-blue-navy-blue-darker-abstract-wallpaper_551880-767.jpg?semt=ais_incoming&w=740&q=80");
            background-size: cover;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }
    </style>
    '''
    # Must be before other Streamlit widgets
    st.markdown(page_bg_img, unsafe_allow_html=True)
    st.header("Register New Patient")
    if not st.session_state.get("logged_in", False):
        st.warning("Please log in.")
        return
    user_role = st.session_state.get("user_role")
    pid = None  # Initialize pid outside of conditions
    # --- Role-based logic for Patient ID handling ---
    if user_role == "doctor":
        pid_choice = st.radio("Patient ID", ["Auto-generate", "Manual"], horizontal=True)
        if pid_choice == "Manual":
            pid = st.text_input("Enter Patient ID")
        else:
            if st.session_state.get("user"):
                pid = st.session_state.user.get("localId", str(uuid.uuid4())[:8])
            else:
                pid = str(uuid.uuid4())[:8]
            st.info(f"Generated ID: {pid}")
    elif user_role == "patient":
        st.info("Your Patient ID has been automatically set.")
        pid = st.session_state.get("user_uid")
        st.code(f"Patient ID: {pid}")
    else:
        st.warning("You do not have permission to access this page.")
        return
    # --- Rest of the form remains the same ---
    col1, col2 = st.columns(2)
    with col1:
        name = st.text_input("Full Name")
        age = st.number_input("Age", min_value=18, max_value=60, value=30)
        partner_age = st.number_input("Partner Age", min_value=18, max_value=60, value=30)
        gender = st.selectbox("Gender", ["Female", "Male", "Other"])
        bmi_cat = st.selectbox("BMI Category", ["Normal", "Overweight", "Obese", "Underweight"])
        sleep_disorder = st.selectbox("Sleep Disorder", ["N/A", "Yes", "No"])
        prev_ivf = st.number_input("Previous IVF Cycles", min_value=0, value=0)
        prev_di = st.number_input("Previous DI Cycles", min_value=0, value=0)
        prev_preg = st.number_input("Previous Pregnancies", min_value=0, value=0)
    with col2:
        live_births = st.number_input("Live Births", min_value=0, value=0)
        type_trea = st.selectbox("Type of treatment", ["N/A", "IVF", "DI"])
        egg_sou = st.selectbox("Egg source", ["Patient", "Donor"])
        sperm_sou = st.selectbox("Sperm source", ["Donor", "Partner"])
        embryo_creat = st.number_input("Total embryos created", min_value=0, value=0)
        tubal_disease = st.selectbox("Tubal Disease", ["N/A", "Yes", "No"])
        ovulatory_disorder = st.selectbox("Ovulatory Disorder", ["N/A", "Yes", "No"])
        male_factor = st.selectbox("Male Factor", ["N/A", "Yes", "No"])
        endometriosis = st.selectbox("Endometriosis", ["N/A", "Yes", "No"])
    if st.button(" Save Patient"):
        if not pid:
            st.error("Patient ID is required.")
            return
        record = {
            "patient_id": pid,
            "Name": name,
            "Age": int(age),
            "Gender": gender,
            "BMI Category": bmi_cat,
            "Sleep Disorder": sleep_disorder,
            "Previous IVF Cycles": int(prev_ivf),
            "Previous DI Cycles": int(prev_di),
            "Previous Pregnancies": int(prev_preg),
            "Live Births": int(live_births),
            "Type of treatment":type_trea,
            "Egg source":egg_sou,
            "Sperm source":sperm_sou,
            "Total embryos created":embryo_creat,
            "Tubal Disease": tubal_disease,
            "Ovulatory Disorder": ovulatory_disorder,
            "Male Factor": male_factor,
            "Endometriosis": endometriosis,
            "created_at": datetime.datetime.utcnow().isoformat()
        }
        if firestore_db is None:
            st.info("Firestore not configured. Running in demo mode.")
            st.json(record)
        else:
            try:
                firestore_db.collection("patients").document(pid).set(record)
                st.success(f"Patient {name or '(no name)'} (ID: {pid}) registered successfully!")
            except Exception as e:
                st.error(f"Error saving patient: {e}")
        
        # This part is key for first-time patient registration
        # Redirect patient to their dashboard after they save their profile
        if user_role == "patient":
            st.session_state.page = "Dashboard"
        
        st.session_state.patient_saved = True
        st.rerun()

import streamlit as st

import streamlit as st

def add_background_image(image_url):
    st.markdown(
        f"""
        <style>
        .stForm {{
            background-image: url("{image_url}");
            background-size: cover;
            background-position: center;
            padding: 15px;
            border-radius: 10px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
import streamlit as st
import os
import json
from openai import OpenAI
def add_custom_css():
    st.markdown(
        """
        <style>
        /* Increase font size for all form inputs and labels */
        .stForm label, .stForm div[data-baseweb="select"] {
            font-size: 20px !important;
        }
        .stForm input, .stForm select, .stForm textarea {
            font-size: 18px !important;
        }

        /* AI Insights styling */
        .ai-insight {
            font-size: 30px !important;
            color: black !important;
            line-height: 1.5 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

# --- Custom CSS for background image ---


# --- Dummy prediction function, replace with your own ---



def pagemanualprediction():
    add_custom_css()
    st.header("Treatment Success Prediction")
    add_background_image("https://t3.ftcdn.net/jpg/15/59/04/88/360_F_1559048809_RfTO4q8w9P8V7UBCssSvNmZrYx3xrF6P.jpg")

    with st.form("manual_prediction_form"):
        cols = st.columns(3)

        # ---- Column 1 ----
        with cols[0]:
            st.text("Gender: Female")  # fixed
            Age = st.number_input("Age", min_value=18, max_value=60, value=30)
            Partner_Age = st.number_input("Partner Age", min_value=18, max_value=60, value=30)
            Sleep_Duration = st.number_input("Sleep Duration (hours)", min_value=0.0, max_value=24.0, value=7.0)
            Quality_of_Sleep = st.selectbox("Quality of Sleep", ["Good", "Average", "Poor"], index=1)
            Physical_Activity_Level = st.number_input("Physical Activity Level (0-100)", min_value=0, max_value=100, value=50)
            Stress_Level = st.number_input("Stress Level (0-10)", min_value=0, max_value=10, value=5)
            Blood_Pressure = st.text_input("Blood Pressure (e.g., 120/80)", "120/80")
            BMI_Category = st.selectbox("BMI Category", ["Underweight", "Normal", "Overweight", "Obese"], index=1)
            Heart_Rate = st.number_input("Heart Rate (bpm)", min_value=30, max_value=200, value=70)

        # ---- Column 2 ----
        with cols[1]:
            Daily_Steps = st.number_input("Daily Steps", min_value=0, max_value=50000, value=5000)
            Sleep_Disorder = st.selectbox("Sleep Disorder", ["None", "Apnea", "Insomnia", "Other"], index=0)
            Total_previous_IVF_cycles = st.number_input("Total number of previous IVF cycles", min_value=0, value=0)
            Total_previous_DI_cycles = st.number_input("Total number of previous DI cycles", min_value=0, value=0)
            Total_previous_pregnancies_IVF_DI = st.number_input("Total number of previous pregnancies - IVF and DI", min_value=0, value=0)
            Total_previous_live_births_IVF_DI = st.number_input("Total number of previous live births - IVF or DI", min_value=0, value=0)
            Causes_of_infertility_tubal_disease = st.selectbox("Causes of infertility - tubal disease", ["N", "Y"], index=0)
            Causes_of_infertility_ovulatory_disorder = st.selectbox("Causes of infertility - ovulatory disorder", ["N", "Y"], index=0)
            Causes_of_infertility_male_factor = st.selectbox("Causes of infertility - male factor", ["N", "Y"], index=0)

        # ---- Column 3 ----
        with cols[2]:
            Causes_of_infertility_endometriosis = st.selectbox("Causes of infertility - endometriosis", ["N", "Y"], index=0)
            Type_of_treatment_IVF_or_DI = st.selectbox("Type of treatment - IVF or DI", ["IVF", "DI"], index=0)
            Specific_treatment_type = st.selectbox("Specific treatment type", ["IVF", "ICSI", "DI", "Unknown"], index=0)
            Elective_single_embryo_transfer = st.selectbox("Elective single embryo transfer", ["N", "Y"], index=0)
            Egg_source = st.selectbox("Egg source", ["Patient", "Donor", "Other"], index=0)
            Sperm_source = st.selectbox("Sperm source", ["Partner", "Donor", "Other"], index=0)
            Fresh_cycle = st.selectbox("Fresh cycle", ["Y", "N"], index=0)
            Frozen_cycle = st.selectbox("Frozen cycle", ["Y", "N"], index=1)
            Total_embryos_created = st.number_input("Total embryos created", min_value=0, max_value=50, value=5)
            Embryos_transferred = st.number_input("Embryos transferred", min_value=0, max_value=10, value=2)

        submitted = st.form_submit_button("Predict")

        if submitted:
            patient_data = {
                "Gender": "Female",
                "Age": Age,
                "Partner Age": Partner_Age,
                "Sleep Duration": Sleep_Duration,
                "Quality of Sleep": Quality_of_Sleep,
                "Physical Activity Level": Physical_Activity_Level,
                "Stress Level": Stress_Level,
                "Blood Pressure": Blood_Pressure,
                "BMI Category": BMI_Category,
                "Heart Rate": Heart_Rate,
                "Daily Steps": Daily_Steps,
                "Sleep Disorder": Sleep_Disorder,
                "Total number of previous IVF cycles": Total_previous_IVF_cycles,
                "Total number of previous DI cycles": Total_previous_DI_cycles,
                "Total number of previous pregnancies - IVF and DI": Total_previous_pregnancies_IVF_DI,
                "Total number of previous live births - IVF or DI": Total_previous_live_births_IVF_DI,
                "Causes of infertility - tubal disease": Causes_of_infertility_tubal_disease,
                "Causes of infertility - ovulatory disorder": Causes_of_infertility_ovulatory_disorder,
                "Causes of infertility - male factor": Causes_of_infertility_male_factor,
                "Causes of infertility - endometriosis": Causes_of_infertility_endometriosis,
                "Type of treatment - IVF or DI": Type_of_treatment_IVF_or_DI,
                "Specific treatment type": Specific_treatment_type,
                "Elective single embryo transfer": Elective_single_embryo_transfer,
                "Egg source": Egg_source,
                "Sperm source": Sperm_source,
                "Fresh cycle": Fresh_cycle,
                "Frozen cycle": Frozen_cycle,
                "Total embryos created": Total_embryos_created,
                "Embryos transferred": Embryos_transferred,
            }

            prob, _ = predict_patient_with_model_debug(patient_data)
            if prob is not None:
                prob_text = f"Predicted IVF Success Probability: {prob:.1f} %"
                st.markdown(f'<p style="color:black; font-weight:bold; font-size:28px;">{prob_text}</p>', unsafe_allow_html=True)


                # --- AI Insights Block ---
                OPENAI_KEY = os.getenv("OPENAI_API_KEY", "")
                if not OPENAI_KEY:
                    st.warning("AI suggestions unavailable (missing OpenAI key).")
                else:
                    client = OpenAI(api_key=OPENAI_KEY)
                    prompt = (
                        "You are an IVF clinical assistant.\n"

                        f"Predicted IVF success probability: {prob:.1f}%.\n"
                        "Summarize the case in a medical style; highlight key influencing factors and suggest 3 concrete supportive lifestyle actions with credible links (Mayo Clinic, NHS, CoFertility)."
                    )
                    try:
                        resp = client.chat.completions.create(
                            model="gpt-4o-mini",
                            messages=[{"role": "user", "content": prompt}],
                            temperature=0.8,
                            max_tokens=400
                        )
                        insight_text = resp.choices[0].message.content
                        st.markdown('<h2 style="color:black; font-weight:bold;">🧠 AI-Generated IVF Insights</h2>', unsafe_allow_html=True)

                        st.markdown(f'<div class="ai-insight">{insight_text}</div>', unsafe_allow_html=True)
                        st.caption("Educational purpose only.")
                        
                        #st.markdown(insight_text)
                       # st.caption("Educational purpose only.")
                    except Exception as e:
                        st.error(f"AI insight generation failed: {e}")
            else:
                st.error("Prediction failed. Check model or input data.")






# --- Logout ---
def page_logout():
    st.info("Logging out...")
    st.session_state.logged_in = False
    st.session_state.user = None
    st.session_state.page = "Login/Signup"
    st.rerun()
# Page router
page = st.session_state.page
if page == "Login/Signup":
    page_login_signup(auth, firestore_db)
elif page == "Register Patient":
    page_register_patient()
elif page == "Dashboard":
    page_dashboard()
elif page == "Clinical Documentation":
    page_upload_reports()
elif page == "Live Metrics":
    page_realtime_dashboard()
elif page == "Advanced Analytics":
    page_ai_insights()
elif page == "Manual Prediction":
    pagemanualprediction()
elif page == "Logout":
    page_logout()
else:
    st.write("Unknown page")