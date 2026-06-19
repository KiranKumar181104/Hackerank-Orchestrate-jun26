import base64
import io
import os
import logging
from pathlib import Path
from typing import Tuple, Optional
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)

def process_image(image_path: Path, max_edge: int = 1568, quality: int = 85) -> Tuple[bool, Optional[str], str]:
    """
    Loads, transposes based on EXIF, downscales if larger than max_edge,
    and returns a base64 encoded JPEG.
    
    Returns:
        (success, base64_str, error_message)
    """
    if not image_path.exists():
        return False, None, f"Image file not found: {image_path}"
        
    try:
        # Load image
        img = Image.open(image_path)
        
        # Correct orientation based on EXIF
        try:
            img = ImageOps.exif_transpose(img)
        except Exception as exif_err:
            logger.warning(f"Failed to read/apply EXIF transpose for {image_path}: {exif_err}")
            
        # Convert mode to RGB if not already (JPEGs require RGB)
        if img.mode != "RGB":
            img = img.convert("RGB")
            
        # Downscale long edge if needed
        w, h = img.size
        if max(w, h) > max_edge:
            if w > h:
                new_w = max_edge
                new_h = int(h * (max_edge / w))
            else:
                new_h = max_edge
                new_w = int(w * (max_edge / h))
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            
        # Save to buffer
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        base64_data = base64.b64encode(buf.getvalue()).decode("utf-8")
        
        return True, base64_data, ""
        
    except UnidentifiedImageError:
        return False, None, f"File at {image_path} is not a valid image or is corrupted."
    except Exception as e:
        return False, None, f"Unexpected error processing image {image_path}: {str(e)}"
