import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import torch
import numpy as np
from pinn_model import train_pinn

app = FastAPI(
    title="Expert Thermal - PINN Demo API",
    description="Interactive Physics-Informed Neural Network (PINN) for 1D Heat Conduction",
    version="1.0.0"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model state
pinn_model = None
current_alpha = 0.05
is_training = False

class TrainRequest(BaseModel):
    epochs: int = 1000
    lr: float = 0.001
    alpha: float = 0.05

class PredictRequest(BaseModel):
    x: float
    t: float

@app.get("/status")
def get_status():
    return {
        "model_loaded": pinn_model is not None,
        "is_training": is_training,
        "current_alpha": current_alpha
    }

@app.post("/train")
def train_model(req: TrainRequest):
    global pinn_model, current_alpha, is_training
    is_training = True
    try:
        current_alpha = req.alpha
        # Train model synchronously for this demo
        pinn_model = train_pinn(
            epochs=req.epochs, 
            lr=req.lr, 
            alpha=req.alpha
        )
        is_training = False
        return {"status": "success", "message": f"Model trained for {req.epochs} epochs."}
    except Exception as e:
        is_training = False
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict")
def predict_temperature(req: PredictRequest):
    global pinn_model, current_alpha
    if pinn_model is None:
        raise HTTPException(status_code=400, detail="Model is not trained yet. Call /train first.")
    
    # Run prediction
    pinn_model.eval()
    with torch.no_grad():
        x_val = torch.tensor([[req.x]], dtype=torch.float32)
        t_val = torch.tensor([[req.t]], dtype=torch.float32)
        pred = pinn_model(x_val, t_val).item()
        
    # Analytical solution: u(x, t) = exp(-pi^2 * alpha * t) * sin(pi * x)
    analytical = np.exp(- (np.pi ** 2) * current_alpha * req.t) * np.sin(np.pi * req.x)
    
    return {
        "x": req.x,
        "t": req.t,
        "predicted_temp": pred,
        "analytical_temp": float(analytical),
        "absolute_error": float(abs(pred - analytical))
    }

@app.get("/mesh")
def get_mesh_results(nx: int = 40, nt: int = 40):
    global pinn_model, current_alpha
    if pinn_model is None:
        raise HTTPException(status_code=400, detail="Model is not trained yet. Call /train first.")
        
    pinn_model.eval()
    
    # Generate evaluation meshgrid
    x_space = np.linspace(0, 1, nx)
    t_space = np.linspace(0, 1, nt)
    
    X, T = np.meshgrid(x_space, t_space)
    
    # Flatten to predict
    x_flat = X.flatten().reshape(-1, 1)
    t_flat = T.flatten().reshape(-1, 1)
    
    with torch.no_grad():
        x_tensor = torch.tensor(x_flat, dtype=torch.float32)
        t_tensor = torch.tensor(t_flat, dtype=torch.float32)
        u_pred = pinn_model(x_tensor, t_tensor).numpy().flatten()
        
    u_analytical = np.exp(- (np.pi ** 2) * current_alpha * t_flat) * np.sin(np.pi * x_flat)
    u_analytical = u_analytical.flatten()
    
    # Reshape back to grid
    U_pred = u_pred.reshape(nt, nx).tolist()
    U_analytical = u_analytical.tolist()
    
    return {
        "x": x_space.tolist(),
        "t": t_space.tolist(),
        "predicted": U_pred,
        "analytical": U_analytical,
        "alpha": current_alpha
    }

# Serve frontend static page
@app.get("/")
def read_root():
    return FileResponse(os.path.join(os.path.dirname(__file__), "index.html"))

if __name__ == "__main__":
    import uvicorn
    # Automatically train a default model first so the app works immediately
    print("Pre-training default PINN model...")
    pinn_model = train_pinn(epochs=800, alpha=current_alpha)
    print("FastAPI running on http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)
