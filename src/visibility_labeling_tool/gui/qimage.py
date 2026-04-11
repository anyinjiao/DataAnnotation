import numpy as np
import cv2
from PyQt5 import QtGui
import sip

def ndarray_to_qimage(img: np.ndarray) -> QtGui.QImage:
    """
    Safely convert an OpenCV ndarray (BGR/Grayscale/BGRA) to a QImage (PyQt5).
    Performs zero-copy when possible; converts color space and format when necessary.
    """
    if img is None:
        raise ValueError("img is None")

    # Ensure the array has contiguous memory
    img = np.ascontiguousarray(img)

    if img.ndim == 2:
        # Grayscale image
        h, w = img.shape
        qimg = QtGui.QImage(
            sip.voidptr(img.ctypes.data), w, h, img.strides[0],
            QtGui.QImage.Format_Grayscale8
        )
        qimg._np = img  # Keep a reference to prevent garbage collection
        return qimg

    if img.ndim == 3:
        h, w, c = img.shape
        if c == 3:
            # Prefer BGR888 format if available; otherwise convert to RGB
            if hasattr(QtGui.QImage, "Format_BGR888"):
                qimg = QtGui.QImage(
                    sip.voidptr(img.ctypes.data), w, h, img.strides[0],
                    QtGui.QImage.Format_BGR888
                )
                qimg._np = img
                return qimg
            else:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                rgb = np.ascontiguousarray(rgb)
                qimg = QtGui.QImage(
                    sip.voidptr(rgb.ctypes.data), w, h, rgb.strides[0],
                    QtGui.QImage.Format_RGB888
                )
                qimg._np = rgb
                return qimg
        elif c == 4:
            # BGRA → Prefer BGRA8888; otherwise convert to RGBA
            if hasattr(QtGui.QImage, "Format_BGRA8888"):
                qimg = QtGui.QImage(
                    sip.voidptr(img.ctypes.data), w, h, img.strides[0],
                    QtGui.QImage.Format_BGRA8888
                )
                qimg._np = img
                return qimg
            else:
                rgba = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
                rgba = np.ascontiguousarray(rgba)
                qimg = QtGui.QImage(
                    sip.voidptr(rgba.ctypes.data), w, h, rgba.strides[0],
                    QtGui.QImage.Format_RGBA8888
                )
                qimg._np = rgba
                return qimg

    raise ValueError(f"Unsupported image shape: {img.shape}")
