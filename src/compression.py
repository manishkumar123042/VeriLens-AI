import cv2
import numpy as np

def compress(image, quality):
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    decoded = cv2.imdecode(data, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    mse = float(np.mean((image.astype(np.float32) - rgb)**2))
    psnr = cv2.PSNR(image, rgb) if mse else None
    return rgb, dict(quality=quality, KiB=len(data)/1024, MSE=mse, PSNR_dB=psnr)
