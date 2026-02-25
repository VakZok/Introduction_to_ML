'''
Created on 20.06.2025

@author: Linda Schneider
'''

import numpy as np
import cv2

# do not import more modules!
# trägt ines vor

def simpleAlignment(img, size=128):
    """
    param img: Input image (grayscale)
    param size: Size of the output canvas (default 128x128)
    return: Aligned image centered on a canvas of defined size
    This function performs a simple alignment of the input image by:
    - Resize input image (OpenCV)
    - Binarize using Otsu threshold (OpenCV)
    - Compute bounding box of foreground
    - Extract and resize ROI to half the canvas size (OpenCV for resizing)
    - Center it on a canvas of defined size
    """
    # Step 1: Resize input
    img = cv2.resize(img, (size, size))

    # Step 2: Apply Otsu threshold
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    #tresh binarze piture

    # Step 3: Find non-zero pixel coordinates using NumPy
    # Hint: Return black image if empty
    y_coords, x_coords = np.where(thresh > 0)
    if len(x_coords) == 0 or len(y_coords) == 0: # leeres bild falls gar kein foregorund object gefunden
        # No foreground pixels found
        return np.zeros((size, size), dtype=np.uint8)

    # Step 4: Crop the region of interest from the original image
    roi = img[y_coords.min():y_coords.max() + 1, x_coords.min():x_coords.max() + 1]

    # Step 5: Resize ROI to half the canvas size using OpenCV
    roi_size = size // 2
    roi_resized = cv2.resize(roi, (roi_size, roi_size))

    # Step 6: Place resized ROI centered in a blank canvas
    canvas = np.zeros((size, size), dtype=np.uint8)
    y_offset = (size - roi_size) // 2
    x_offset = (size - roi_size) // 2
    canvas[y_offset:y_offset + roi_size, x_offset:x_offset + roi_size] = roi_resized

    return canvas