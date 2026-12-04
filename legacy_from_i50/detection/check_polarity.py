#!/usr/bin/env python3
"""Check if markers are BRIGHT or DARK relative to background"""
import numpy as np
import cv2

img = cv2.imread("/home/priyanshu/datasets/marker_markerless/Marker-Markerless-Transition/dataset/markered/0000.png",
                 cv2.IMREAD_GRAYSCALE)
gt = np.loadtxt("/home/priyanshu/datasets/marker_markerless/Marker-Markerless-Transition/dataset/marker_shift/0000.txt")

print("Image overall: mean=%.1f, median=%.1f" % (img.mean(), np.median(img)))
print("\nPixel values AT marker locations (from GT):")
vals = []
for x, y, dx, dy in gt[:10]:
    xi, yi = int(round(x)), int(round(y))
    if 0 <= yi < img.shape[0] and 0 <= xi < img.shape[1]:
        v = img[yi, xi]
        vals.append(v)
        print("  Marker at (%.0f,%.0f): pixel value = %d" % (x, y, v))

vals = np.array(vals)
print("\nMarker pixels:     mean=%.1f" % vals.mean())
print("Background (overall): mean=%.1f" % img.mean())
if vals.mean() > img.mean():
    print("\n>>> Markers are BRIGHT (use THRESH_BINARY, markers > threshold)")
else:
    print("\n>>> Markers are DARK (use THRESH_BINARY_INV or invert)")

# Suggest a threshold
print("\nSuggested threshold (between marker and background):")
print("   Try: %d" % int((vals.mean() + img.mean()) / 2))
