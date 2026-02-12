"""
Script to download Depth Anything V2 model from HuggingFace
"""
from pathlib import Path
from transformers import AutoModelForDepthEstimation, AutoImageProcessor

# Models directory
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
LOCAL_DIR = MODELS_DIR / "depth_anything_v2"


def download_model():
    """Download Depth Anything V2 Small model from HuggingFace"""
    
    print("=" * 60)
    print("Downloading Depth Anything V2 Small Model")
    print("=" * 60)
    
    print(f"\nModel: {MODEL_ID}")
    print(f"Save to: {LOCAL_DIR}")
    
    try:
        print("\nDownloading image processor...")
        processor = AutoImageProcessor.from_pretrained(MODEL_ID)
        processor.save_pretrained(str(LOCAL_DIR))
        print("✓ Image processor saved")
        
        print("\nDownloading model weights...")
        model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID)
        model.save_pretrained(str(LOCAL_DIR))
        print("✓ Model weights saved")
        
        # Print size
        total_size = sum(f.stat().st_size for f in LOCAL_DIR.rglob("*") if f.is_file())
        size_mb = total_size / (1024 * 1024)
        print(f"\n  Total size: {size_mb:.2f} MB")
        
    except Exception as e:
        print(f"✗ Failed to download model: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("Download Complete!")
    print("=" * 60)
    return True


if __name__ == "__main__":
    download_model()
