import time
import io
import torch
import numpy as np
from PIL import Image
from fastapi import APIRouter, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse
from typing import Literal
from app.utils.load_model import ModelLoader
from app.utils.process import preprocess_image, postprocess_results

router = APIRouter()
model_loader = ModelLoader()


@router.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_format: Literal["pytorch", "onnx", "tensorrt"] = Form("pytorch"),
    img_size: int = Form(518)
):
    """
    Perform depth estimation on an uploaded image using Depth Anything V2
    
    Args:
        file: Image file to process
        model_format: Model format to use (pytorch, onnx, tensorrt)
        img_size: Input image size
        
    Returns:
        JSON response with depth estimation results and inference time
    """
    try:
        # Read and validate image
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes))
        
        # Preprocess image
        pixel_values, original_size = preprocess_image(image, img_size)
        
        # Perform inference based on format
        start_time = time.time()
        
        if model_format == "pytorch":
            model = model_loader.load_model("pytorch")
            input_tensor = torch.from_numpy(pixel_values).cuda()
            with torch.no_grad():
                outputs = model(input_tensor)
            depth_map = outputs.predicted_depth
            depth_info = postprocess_results(depth_map, original_size)
            
        elif model_format == "onnx":
            session = model_loader.load_model("onnx")
            input_name = session.get_inputs()[0].name
            outputs = session.run(None, {input_name: pixel_values})
            depth_map = outputs[0]
            depth_info = postprocess_results(depth_map, original_size)
            
        elif model_format == "tensorrt":
            engine = model_loader.load_model("tensorrt")
            context = model_loader.get_trt_context()
            
            import tensorrt as trt
            
            # Allocate buffers and run inference
            input_tensor = torch.from_numpy(pixel_values).cuda().contiguous()
            
            # Get output shape from engine
            output_shape = context.get_tensor_shape(engine.get_tensor_name(1))
            output_tensor = torch.empty(list(output_shape), dtype=torch.float32, device="cuda")
            
            # Set tensor addresses
            input_name = engine.get_tensor_name(0)
            output_name = engine.get_tensor_name(1)
            context.set_tensor_address(input_name, input_tensor.data_ptr())
            context.set_tensor_address(output_name, output_tensor.data_ptr())
            
            # Execute
            context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            
            depth_info = postprocess_results(output_tensor, original_size)
        
        inference_time = time.time() - start_time
        
        return JSONResponse(content={
            "success": True,
            "model_format": model_format,
            "inference_time": round(inference_time, 4),
            "depth_info": depth_info
        })
        
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"Model file not found. Please ensure the model is downloaded."
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


@router.get("/models")
async def get_available_models():
    """Get list of available models and their status"""
    models_status = model_loader.get_models_status()
    
    return {
        "models": models_status,
        "supported_formats": ["pytorch", "onnx", "tensorrt"]
    }


@router.get("/health")
async def health_check():
    """Check depth estimation endpoint health"""
    return {
        "status": "healthy",
        "endpoint": "depth",
        "model": "Depth Anything V2 Small",
        "models_loaded": {
            format_name: model_loader.is_model_loaded(format_name)
            for format_name in ["pytorch", "onnx", "tensorrt"]
        }
    }
