from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from classifier import ECCNClassifier
import os
import traceback

app = FastAPI()

# --- CONFIGURATION ---
# Ensure this matches your actual file name
CSV_FILENAME = "us_active_eccns_enhanced - us_active_eccns_enhanced.csv"

# Global variable for the model
classifier_instance = None

@app.on_event("startup")
def startup_event():
    global classifier_instance
    try:
        if os.path.exists(CSV_FILENAME):
            classifier_instance = ECCNClassifier(CSV_FILENAME)
        else:
            print(f"CRITICAL WARNING: {CSV_FILENAME} not found! API will crash on request.")
    except Exception as e:
        print(f"Failed to load model: {e}")
        traceback.print_exc()

# --- REQUEST MODEL (The Gold Standard) ---
class ProductRequest(BaseModel):
    product_text: str

# --- API ENDPOINTS ---

@app.get("/")
def health_check():
    """Simple check to see if API is running"""
    status = "ready" if classifier_instance else "loading_failed"
    return {"status": "online", "model_status": status}

@app.post("/classify")
def classify(req: ProductRequest):
    """
    The main classification endpoint.
    Includes error handling to prevent 500 crashes.
    """
    global classifier_instance
    
    # 1. Check if model is loaded
    if not classifier_instance:
        raise HTTPException(
            status_code=503, 
            detail="Model is not loaded. Check server logs for startup errors."
        )

    # 2. Try to classify
    try:
        result = classifier_instance.classify(req.product_text)
        if not result:
            raise HTTPException(status_code=404, detail="No match found")
            
        return result

    except Exception as e:
        # Log the full error to the terminal
        print("--- SERVER ERROR ---")
        traceback.print_exc()
        # Return a 500 with the actual error message so you can see it
        raise HTTPException(status_code=500, detail=f"Internal Logic Error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)