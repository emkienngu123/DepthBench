"""
Script to convert Depth Anything V2 PyTorch model to ONNX format
"""
from pathlib import Path
import torch
from transformers import AutoModelForDepthEstimation

# Models directory
MODELS_DIR = Path("models")
LOCAL_DIR = MODELS_DIR / "depth_anything_v2"
ONNX_PATH = MODELS_DIR / "depth_anything_v2.onnx"

# Depth Anything V2 default input size
IMG_SIZE = 518


def convert_to_onnx():
    """Convert Depth Anything V2 PyTorch model to ONNX format"""
    
    print("=" * 60)
    print("Converting Depth Anything V2 to ONNX Format")
    print("=" * 60)
    
    if not LOCAL_DIR.exists():
        print(f"\n✗ Model not found at: {LOCAL_DIR}")
        print("  Please run download_model.py first")
        return False
    
    print("\nLoading PyTorch model...")
    try:
        model = AutoModelForDepthEstimation.from_pretrained(str(LOCAL_DIR))
        model.eval()
        model.cuda()
        print("✓ Model loaded")
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        return False
    
    print(f"\nExporting to ONNX with input shape (1, 3, {IMG_SIZE}, {IMG_SIZE})...")
    try:
        dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device="cuda")
        
        torch.onnx.export(
            model,
            dummy_input,
            str(ONNX_PATH),
            opset_version=18,
            input_names=["pixel_values"],
            output_names=["predicted_depth"],
            dynamic_axes={
                "pixel_values": {0: "batch_size"},
                "predicted_depth": {0: "batch_size"}
            }
        )
        
        # Re-save with all external data embedded into a single file
        # (torch.onnx.export with dynamo may create a separate .data file)
        import onnx
        from onnx.external_data_helper import convert_model_to_external_data
        
        data_file = Path(str(ONNX_PATH) + ".data")
        if data_file.exists():
            print("  Embedding external weights into single ONNX file...")
            onnx_model = onnx.load(str(ONNX_PATH), load_external_data=True)
            onnx.save_model(
                onnx_model,
                str(ONNX_PATH),
                save_as_external_data=False
            )
            # Remove leftover .data file
            if data_file.exists():
                data_file.unlink()
            print("  ✓ Weights embedded successfully")
        
        size_mb = ONNX_PATH.stat().st_size / (1024 * 1024)
        print(f"✓ ONNX model saved to: {ONNX_PATH}")
        print(f"  Size: {size_mb:.2f} MB")
        
    except Exception as e:
        print(f"✗ Failed to export to ONNX: {e}")
        return False
    
    # Verify ONNX model
    try:
        import onnx
        onnx_model = onnx.load(str(ONNX_PATH))
        onnx.checker.check_model(onnx_model)
        print("✓ ONNX model verified successfully")
    except ImportError:
        print("  (onnx package not installed, skipping verification)")
    except Exception as e:
        print(f"  ⚠ ONNX verification warning: {e}")
    
    print("\n" + "=" * 60)
    print("Conversion Complete!")
    print("=" * 60)
    return True


if __name__ == "__main__":
    convert_to_onnx()
