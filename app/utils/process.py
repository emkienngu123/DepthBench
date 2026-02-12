import torch
import numpy as np
from PIL import Image
from torchvision import transforms


_IMG_SIZE = 518

# Fixed transform pipeline that always produces (1, 3, 518, 518)
_transform = transforms.Compose([
    transforms.Resize((_IMG_SIZE, _IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def preprocess_image(image: Image.Image, img_size: int = _IMG_SIZE):
    """Preprocess image for Depth Anything V2 inference.
    
    Always resizes to exactly (img_size, img_size) to match 
    the static ONNX/TensorRT input shape.
    
    Returns:
        pixel_values: numpy array of shape (1, 3, img_size, img_size), float32
        original_size: tuple of (width, height)
    """
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    original_size = image.size  # (width, height)
    
    tensor = _transform(image).unsqueeze(0)  # (1, 3, 518, 518)
    pixel_values = tensor.numpy().astype(np.float32)
    
    return pixel_values, original_size


def postprocess_results(depth_output, original_size):
    """Convert depth estimation output to standardized format
    
    Args:
        depth_output: depth map array of shape (H, W) or (1, H, W)
        original_size: original image size (width, height)
    
    Returns:
        dict with depth map metadata
    """
    if isinstance(depth_output, np.ndarray):
        if depth_output.ndim == 3:
            depth_output = depth_output[0]
        depth_h, depth_w = depth_output.shape
    elif isinstance(depth_output, torch.Tensor):
        if depth_output.ndim == 3:
            depth_output = depth_output[0]
        depth_h, depth_w = depth_output.shape
        depth_output = depth_output.cpu().numpy()
    else:
        depth_h, depth_w = 0, 0
    
    return {
        "depth_map_size": {"width": int(depth_w), "height": int(depth_h)},
        "original_size": {"width": original_size[0], "height": original_size[1]},
        "depth_min": float(np.min(depth_output)) if depth_output is not None else 0,
        "depth_max": float(np.max(depth_output)) if depth_output is not None else 0
    }
