import cv2
import numpy as np

def analyze(image):
    h, w, channels = image.shape
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    brightness = gray.mean()
    warnings = []
    if sharpness < 100:
        warnings.append("Possible blur or low texture")
    if brightness < 50 or brightness > 210:
        warnings.append("Extreme average brightness")
    normalized = image.astype(np.float32) / 255
    return gray, dict(width=w, height=h, channels=channels, pixels=h*w,
                      megapixels=round(h*w/1e6, 3), dtype=str(image.dtype),
                      brightness=float(brightness), sharpness=float(sharpness),
                      normalized_range=[float(normalized.min()), float(normalized.max())],
                      warnings=warnings)
