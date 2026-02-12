"""
Script to convert Depth Anything V2 ONNX model to TensorRT engine
"""
from pathlib import Path

# Models directory
MODELS_DIR = Path("models")
ONNX_PATH = MODELS_DIR / "depth_anything_v2.onnx"
ENGINE_PATH = MODELS_DIR / "depth_anything_v2.engine"


def convert_to_tensorrt():
    """Convert Depth Anything V2 ONNX model to TensorRT engine"""
    
    print("=" * 60)
    print("Converting Depth Anything V2 to TensorRT Format")
    print("=" * 60)
    
    if not ONNX_PATH.exists():
        print(f"\n✗ ONNX model not found at: {ONNX_PATH}")
        print("  Please run convert_2_onnx.py first")
        return False
    
    print("\nBuilding TensorRT engine...")
    print("Note: This requires NVIDIA GPU and TensorRT installed")
    
    try:
        import tensorrt as trt
        
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        
        builder = trt.Builder(TRT_LOGGER)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, TRT_LOGGER)
        
        # Parse ONNX model
        print("  Parsing ONNX model...")
        with open(str(ONNX_PATH), "rb") as f:
            if not parser.parse(f.read()):
                for i in range(parser.num_errors):
                    print(f"  Error: {parser.get_error(i)}")
                return False
        print("  ✓ ONNX model parsed")
        
        # Configure builder
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1 GB
        
        # Set optimization profile for dynamic batch
        profile = builder.create_optimization_profile()
        profile.set_shape("pixel_values", (1, 3, 518, 518), (1, 3, 518, 518), (1, 3, 518, 518))
        config.add_optimization_profile(profile)
        
        # Build engine
        print("  Building engine (this may take a few minutes)...")
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine is None:
            print("✗ Failed to build TensorRT engine")
            return False
        
        # Save engine
        with open(str(ENGINE_PATH), "wb") as f:
            f.write(serialized_engine)
        
        size_mb = ENGINE_PATH.stat().st_size / (1024 * 1024)
        print(f"✓ TensorRT engine saved to: {ENGINE_PATH}")
        print(f"  Size: {size_mb:.2f} MB")
        
    except ImportError:
        print("✗ TensorRT is not installed")
        print("  Install with: pip install tensorrt")
        return False
    except Exception as e:
        print(f"✗ Failed to build TensorRT engine: {e}")
        print("  This is normal if TensorRT is not installed or GPU is not available")
        return False
    
    print("\n" + "=" * 60)
    print("Conversion Complete!")
    print("=" * 60)
    return True


if __name__ == "__main__":
    convert_to_tensorrt()
