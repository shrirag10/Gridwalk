# -*- coding: utf-8 -*-
"""
AMR Planner - Image Cleaner
===========================
Image preprocessing and cleanup for map images.
"""

import logging
from typing import Dict, Any, Optional, Callable

import cv2
import numpy as np

from ..config import PipelineConfig

logger = logging.getLogger(__name__)


class ImageCleaner:
    """Cleans and preprocesses map images."""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        
    def clean_image(
        self, 
        input_path: str, 
        output_path: str, 
        cancel_flag: Optional[Callable[[], bool]] = None,
        use_adaptive_threshold: bool = False
    ) -> Dict[str, Any]:
        """
        Clean and preprocess a map image.
        
        Handles noisy JPEG lidar/SLAM maps by using Otsu's auto-threshold
        and morphological cleaning to produce a clean binary occupancy map
        (white = free space, black = obstacles).
        
        Args:
            input_path: Path to input image
            output_path: Path for cleaned output image
            cancel_flag: Optional callable returning True to cancel
            use_adaptive_threshold: Use adaptive instead of simple threshold
            
        Returns:
            Dict with 'success' bool and either 'output_path' or 'error'
        """
        try:
            img = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"Could not load: {input_path}")
            
            original_shape = img.shape
            
            # Gaussian blur to suppress JPEG artifacts while preserving wall detail
            img = cv2.GaussianBlur(img, (5, 5), 0.8)
            
            if cancel_flag and cancel_flag():
                return {'success': False, 'error': 'Cancelled'}
            
            # Thresholding — use Otsu for auto-detection of optimal split
            if use_adaptive_threshold:
                binary = cv2.adaptiveThreshold(
                    img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY, 11, 2
                )
            else:
                _, binary = cv2.threshold(
                    img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )
            
            # Auto-detect background: more white pixels = white background
            # Ensure output is white=free, black=obstacle
            white_pixels = np.sum(binary > 127)
            black_pixels = np.sum(binary <= 127)
            if black_pixels > white_pixels:
                binary = cv2.bitwise_not(binary)
            
            # Light morphological cleaning: remove small noise without eroding walls
            if self.config.noise_removal:
                clean_kernel = np.ones((3, 3), np.uint8)
                binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, clean_kernel)
            
            cv2.imwrite(output_path, binary)
            
            logger.info(f"Image cleanup complete: {original_shape}")
            return {
                'success': True, 
                'output_path': output_path,
                'original_shape': original_shape
            }
            
        except Exception as e:
            logger.error(f"Image cleanup failed: {e}")
            return {'success': False, 'error': str(e)}
