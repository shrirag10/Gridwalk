# -*- coding: utf-8 -*-
"""
AMR Planner - Interactive Waypoint Placer
==========================================
Interactive waypoint placement on map images.
"""

import json
import pickle
import logging
from typing import Dict, List, Tuple, Optional, Any

import cv2
import numpy as np

from ..config import PipelineConfig

logger = logging.getLogger(__name__)


class InteractiveWaypointPlacer:
    """Handles interactive waypoint placement on map images."""
    
    # Waypoint type colors (for visualization)
    COLORS: Dict[str, str] = {
        'station': '#FFD700',   # Gold
        'pickup': '#FF8C00',    # Dark Orange
        'dropoff': '#FF00FF',   # Magenta
        'charging': '#00BFFF',  # Deep Sky Blue
        'junction': '#00FF00',  # Lime
        'room': '#228B22'       # Forest Green
    }
    
    # ID prefixes by type
    PREFIXES: Dict[str, str] = {
        'station': 'WP',
        'pickup': 'PU',
        'dropoff': 'DO',
        'charging': 'CH',
        'junction': 'JN',
        'room': 'RM'
    }
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.waypoints: List[Dict[str, Any]] = []
        self.current_type: str = 'station'
        self.counter: Dict[str, int] = {k: 0 for k in self.COLORS}
        
        # Map data
        self.original_map: Optional[np.ndarray] = None
        self.binary_map: Optional[np.ndarray] = None
        self.danger_zone: Optional[np.ndarray] = None
        self.height: int = 0
        self.width: int = 0
        
    def load_map(self, path: str) -> bool:
        """Load a map image for waypoint placement."""
        try:
            self.original_map = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if self.original_map is None:
                raise ValueError(f"Could not load: {path}")
            
            self.height, self.width = self.original_map.shape
            
            # Gaussian blur to suppress JPEG artifacts while preserving wall detail
            blurred = cv2.GaussianBlur(self.original_map, (5, 5), 0.8)
            
            # Otsu's auto-threshold for optimal binary split
            _, binary = cv2.threshold(
                blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            
            # Auto-detect background polarity: ensure white=free, black=obstacle
            white_pixels = np.sum(binary > 127)
            black_pixels = np.sum(binary <= 127)
            if black_pixels > white_pixels:
                binary = cv2.bitwise_not(binary)
            
            # Light morphological cleaning: remove small noise without eroding walls
            clean_kernel = np.ones((3, 3), np.uint8)
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, clean_kernel)
            
            # Mask exterior region (outside factory walls)
            binary = self._mask_exterior(binary)
            
            self.binary_map = binary
            
            # Create danger zone (dilated obstacles)
            obstacles = cv2.bitwise_not(self.binary_map)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            self.danger_zone = cv2.bitwise_not(cv2.dilate(obstacles, kernel))
            
            logger.info(f"Map loaded for waypoint placement: {self.width}x{self.height}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load map: {e}")
            return False
    
    def _mask_exterior(self, binary_map: np.ndarray) -> np.ndarray:
        """Mask exterior region of a lidar/factory map via heavy wall dilation + flood fill."""
        h, w = binary_map.shape
        
        # Heavily dilate walls to create solid factory footprint
        obstacles = cv2.bitwise_not(binary_map)
        fill_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
        factory_fill = cv2.dilate(obstacles, fill_kernel)
        
        # Flood fill from borders to find exterior
        closed_free = cv2.bitwise_not(factory_fill)
        flood_mask = np.zeros((h + 2, w + 2), np.uint8)
        exterior = closed_free.copy()
        fill_value = 128
        
        for x in range(w):
            if exterior[0, x] == 255:
                cv2.floodFill(exterior, flood_mask, (x, 0), fill_value)
            if exterior[h - 1, x] == 255:
                cv2.floodFill(exterior, flood_mask, (x, h - 1), fill_value)
        for y in range(h):
            if exterior[y, 0] == 255:
                cv2.floodFill(exterior, flood_mask, (0, y), fill_value)
            if exterior[y, w - 1] == 255:
                cv2.floodFill(exterior, flood_mask, (w - 1, y), fill_value)
        
        exterior_mask = (exterior == fill_value).astype(np.uint8) * 255
        interior_zone = cv2.bitwise_not(exterior_mask)
        
        return cv2.bitwise_and(binary_map, interior_zone)
    
    def is_valid_position(self, x: int, y: int) -> bool:
        """Check if position is valid for waypoint placement."""
        if self.danger_zone is None:
            return False
        if not (0 <= x < self.width and 0 <= y < self.height):
            return False
        return self.danger_zone[int(y), int(x)] > 0
    
    def add_waypoint(self, x: float, y: float) -> Optional[Dict[str, Any]]:
        """
        Add a waypoint at the specified position.
        
        Args:
            x: X coordinate in pixels
            y: Y coordinate in pixels
            
        Returns:
            Waypoint dict if successful, None if invalid position
        """
        if not self.is_valid_position(int(x), int(y)):
            logger.warning(f"Invalid waypoint position: ({x}, {y})")
            return None
        
        self.counter[self.current_type] += 1
        count = self.counter[self.current_type]
        
        waypoint = {
            'id': f"{self.PREFIXES[self.current_type]}{count}",
            'name': f"{self.current_type.title()} {count}",
            'type': self.current_type,
            'x': x,
            'y': y,
            'grid': (int(x // self.config.grid_size), int(y // self.config.grid_size)),
            'dwell_time': 2.0,
            'orientation': 0.0
        }
        
        self.waypoints.append(waypoint)
        logger.info(f"Added waypoint: {waypoint['id']} at ({x}, {y})")
        return waypoint
    
    def remove_last_waypoint(self) -> bool:
        """Remove the most recently added waypoint."""
        if self.waypoints:
            wp = self.waypoints.pop()
            self.counter[wp['type']] -= 1
            logger.info(f"Removed waypoint: {wp['id']}")
            return True
        return False
    
    def clear_waypoints(self) -> None:
        """Clear all waypoints."""
        self.waypoints = []
        self.counter = {k: 0 for k in self.COLORS}
        logger.info("All waypoints cleared")
    
    def save_waypoints(self, path: str = 'waypoints.pkl') -> bool:
        """Save waypoints to pickle and JSON files."""
        try:
            # Save pickle
            with open(path, 'wb') as f:
                pickle.dump(self.waypoints, f)
            
            # Save JSON alongside
            json_path = path.replace('.pkl', '.json')
            with open(json_path, 'w') as f:
                json.dump(self.waypoints, f, indent=2)
            
            logger.info(f"Saved {len(self.waypoints)} waypoints to {path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save waypoints: {e}")
            return False
    
    def load_waypoints(self, path: str) -> bool:
        """Load waypoints from a pickle file."""
        try:
            with open(path, 'rb') as f:
                self.waypoints = pickle.load(f)
            
            # Rebuild counters
            self.counter = {k: 0 for k in self.COLORS}
            for wp in self.waypoints:
                wp_type = wp.get('type', 'station')
                if wp_type in self.counter:
                    self.counter[wp_type] += 1
            
            logger.info(f"Loaded {len(self.waypoints)} waypoints from {path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load waypoints: {e}")
            return False
