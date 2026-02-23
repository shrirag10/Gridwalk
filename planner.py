"""
AMR Mission Planner v4.0 - Complete Production-Ready System
============================================================
A comprehensive autonomous mobile robot (AMR) mission planning system
for industrial floor line feeding and material flow activities.

Features:
- DXF/VMAP to PNG conversion
- Interactive waypoint placement  
- A* path planning with penalty/reward system
- Manhattan-style movement with Bezier curve smoothing
- Edge types: Straight line, Bezier curve, Pivot
- Metric/pixel coordinate export
- Real-time robot simulation

Author: AMR Systems
Version: 4.0
"""

import os
import sys
import json
import time
import pickle
import logging
import math
import heapq
import itertools
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

try:
    import ezdxf
    EZDXF_AVAILABLE = True
except ImportError:
    EZDXF_AVAILABLE = False
    print("Warning: ezdxf not available. DXF conversion disabled.")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler('amr_planner.log'), logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


# =============================================================================
# ENUMS
# =============================================================================

class PipelineStage(Enum):
    DXF_CONVERSION = "dxf_conversion"
    VMAP_CONVERSION = "vmap_conversion"
    IMAGE_CLEANUP = "image_cleanup"
    WAYPOINT_PLACEMENT = "waypoint_placement"
    WAYPOINT_EXPORT = "waypoint_export"
    PATH_PLANNING = "path_planning"
    PATH_SIMULATION = "path_simulation"
    ROBOT_EXPORT = "robot_export"

class MissionMode(Enum):
    SINGLE = "single"
    VISIT_ALL = "visit_all"
    OPTIMIZED = "optimized"

class EdgeType(Enum):
    STRAIGHT_LINE = "straight_line"
    BEZIER_CURVE = "bezier_curve"
    PIVOT = "pivot"

class RobotState(Enum):
    IDLE = "idle"
    MOVING = "moving"
    PAUSED = "paused"
    COMPLETED = "completed"
    PIVOTING = "pivoting"

class Theme(Enum):
    LIGHT = "light"
    DARK = "dark"


# =============================================================================
# THEME MANAGER
# =============================================================================

class ThemeManager:
    """Manages application theming with light/dark mode support."""
    
    THEMES = {
        Theme.LIGHT: {
            'bg': '#f0f0f0', 'fg': '#000000', 'accent': '#0078d4',
            'panel_bg': '#ffffff', 'border': '#cccccc',
            'button_bg': '#e1e1e1', 'button_fg': '#000000',
            'success': '#28a745', 'warning': '#ffc107', 'error': '#dc3545',
            'map_bg': '#ffffff', 'path_color': '#0066cc',
            'robot_color': '#ff4444', 'grid_color': '#dddddd'
        },
        Theme.DARK: {
            'bg': '#1e1e1e', 'fg': '#ffffff', 'accent': '#0a84ff',
            'panel_bg': '#2d2d2d', 'border': '#404040',
            'button_bg': '#3c3c3c', 'button_fg': '#ffffff',
            'success': '#32d74b', 'warning': '#ffd60a', 'error': '#ff453a',
            'map_bg': '#252525', 'path_color': '#4da6ff',
            'robot_color': '#ff6b6b', 'grid_color': '#383838'
        }
    }
    
    def __init__(self):
        self.current_theme = Theme.DARK
        
    def get_colors(self) -> Dict[str, str]:
        return self.THEMES[self.current_theme]
    
    def toggle_theme(self) -> Theme:
        self.current_theme = Theme.LIGHT if self.current_theme == Theme.DARK else Theme.DARK
        return self.current_theme
    
    def apply_to_widget(self, widget, role='bg'):
        colors = self.get_colors()
        try:
            if role == 'panel':
                widget.configure(bg=colors['panel_bg'])
            elif role == 'button':
                widget.configure(bg=colors['button_bg'], fg=colors['button_fg'])
            else:
                widget.configure(bg=colors['bg'], fg=colors['fg'])
        except:
            pass


# =============================================================================
# UNDO/REDO MANAGER
# =============================================================================

class UndoManager:
    """Manages undo/redo operations for waypoints and paths."""
    
    def __init__(self, max_history: int = 50):
        self.undo_stack: List[Dict[str, Any]] = []
        self.redo_stack: List[Dict[str, Any]] = []
        self.max_history = max_history
        
    def push(self, action_type: str, data: Any, reverse_data: Any = None):
        """Push an action to the undo stack."""
        self.undo_stack.append({
            'type': action_type,
            'data': data,
            'reverse_data': reverse_data,
            'timestamp': time.time()
        })
        if len(self.undo_stack) > self.max_history:
            self.undo_stack.pop(0)
        self.redo_stack.clear()
        
    def undo(self) -> Optional[Dict[str, Any]]:
        """Pop and return the last action for undoing."""
        if not self.undo_stack:
            return None
        action = self.undo_stack.pop()
        self.redo_stack.append(action)
        return action
    
    def redo(self) -> Optional[Dict[str, Any]]:
        """Pop and return the last undone action for redoing."""
        if not self.redo_stack:
            return None
        action = self.redo_stack.pop()
        self.undo_stack.append(action)
        return action
    
    def can_undo(self) -> bool:
        return len(self.undo_stack) > 0
    
    def can_redo(self) -> bool:
        return len(self.redo_stack) > 0
    
    def clear(self):
        self.undo_stack.clear()
        self.redo_stack.clear()


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class Position:
    X: float
    Y: float
    Z: float = 0.0
    
    def to_dict(self):
        return {"X": self.X, "Y": self.Y, "Z": self.Z}

@dataclass
class Pose:
    Position: Position = None
    Theta: float = 0.0
    
    def to_dict(self):
        return {
            "__typename": "Pose",
            "Position": self.Position.to_dict() if self.Position else None,
            "Theta": self.Theta
        }

@dataclass
class Location:
    ID: str = ""
    Name: str = ""
    Priority: Optional[int] = None
    ObscuredBy: Optional[str] = None
    Pose: Pose = None
    waypoint_type: str = "station"
    dwell_time: float = 0.0
    
    def to_dict(self):
        return {
            "__typename": "Edge",
            "ID": self.ID,
            "Name": self.Name,
            "Priority": self.Priority,
            "ObscuredBy": self.ObscuredBy,
            "Pose": self.Pose.to_dict() if self.Pose else None,
            "Type": self.waypoint_type,
            "DwellTime": self.dwell_time
        }

@dataclass
class EdgeSegment:
    edge_type: EdgeType
    start_point: Tuple[float, float]
    end_point: Tuple[float, float]
    start_orientation: float = 0.0
    end_orientation: float = 0.0
    control_points: Optional[List[Tuple[float, float]]] = None
    pivot_angle: Optional[float] = None
    allow_rotation_during_movement: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        data = {
            "edge_type": self.edge_type.value,
            "start_point": {"x": self.start_point[0], "y": self.start_point[1]},
            "end_point": {"x": self.end_point[0], "y": self.end_point[1]},
            "start_orientation": self.start_orientation,
            "end_orientation": self.end_orientation,
            "allow_rotation_during_movement": self.allow_rotation_during_movement
        }
        if self.control_points:
            data["control_points"] = [{"x": p[0], "y": p[1]} for p in self.control_points]
        if self.pivot_angle is not None:
            data["pivot_angle"] = self.pivot_angle
        return data

@dataclass
class PipelineConfig:
    # DXF Conversion
    dxf_dpi: int = 400
    dxf_linewidth: float = 1.5
    dxf_margin: float = 8.0
    
    # Image Cleanup
    noise_removal: bool = True
    morphology_kernel_size: int = 3
    gaussian_blur_sigma: float = 0.5
    
    # Waypoint System
    grid_size: int = 10
    pixels_per_meter: float = 50.0
    safety_margin: int = 15
    waypoint_size: int = 20
    
    # Path Planning
    turn_radius: int = 30
    path_smoothing: bool = True
    optimization_enabled: bool = True
    manhattan_style: bool = True
    use_penalties: bool = True
    coordinate_scale_factor: float = 1.0
    
    # Edge Type Settings
    pivot_threshold: float = 90.0
    smooth_turn_threshold: float = 45.0
    
    # Penalty System
    wall_proximity_penalty: float = 10.0
    caution_zone_penalty: float = 3.0
    corridor_reward: float = 0.7
    turn_penalty: float = 0.5
    
    # Safety Zones
    danger_zone_kernel: int = 7
    caution_zone_kernel: int = 15
    safe_zone_kernel: int = 25
    
    # Simulation
    robot_radius: int = 15
    robot_speed: float = 150.0
    simulation_fps: int = 30
    
    # Output
    export_intermediate_points: bool = True
    intermediate_point_spacing: float = 20.0
    coordinate_system: str = "pixels"


# =============================================================================
# PIPELINE STATE
# =============================================================================

class PipelineState:
    def __init__(self):
        self.current_stage = None
        self.completed_stages = set()
        self.data = {}
        self.config = PipelineConfig()
        
    def set_stage_complete(self, stage: PipelineStage, data: Any = None):
        self.completed_stages.add(stage)
        if data is not None:
            self.data[stage.value] = data
        logger.info(f"Stage {stage.value} completed")


# =============================================================================
# DXF CONVERTER
# =============================================================================

class DXFConverter:
    def __init__(self, config: PipelineConfig):
        self.config = config
        
    def detect_color_scheme(self, entities) -> str:
        colors = []
        for entity in list(entities)[:50]:
            if hasattr(entity.dxf, 'color'):
                colors.append(entity.dxf.color)
        if not colors:
            return "black_on_white"
        return "white_on_black" if colors.count(7) > colors.count(0) else "black_on_white"
    
    def convert_dxf_to_png(self, dxf_path: str, output_path: str, cancel_flag=None) -> Dict[str, Any]:
        if not EZDXF_AVAILABLE:
            return {'success': False, 'error': 'ezdxf not available'}
            
        try:
            logger.info(f"Converting DXF: {dxf_path}")
            doc = ezdxf.readfile(dxf_path)
            msp = doc.modelspace()
            entities = list(msp)
            
            if not entities:
                raise ValueError("No entities found in DXF file")
            
            color_scheme = self.detect_color_scheme(entities)
            bg_color = 'white' if color_scheme == "black_on_white" else 'black'
            line_color = 'black' if color_scheme == "black_on_white" else 'white'
            
            fig = Figure(figsize=(12, 12), dpi=self.config.dxf_dpi)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.axis('off')
            ax.set_facecolor(bg_color)
            
            bounds = {'min_x': float('inf'), 'min_y': float('inf'),
                     'max_x': float('-inf'), 'max_y': float('-inf')}
            
            def update_bounds(x, y):
                bounds['min_x'] = min(bounds['min_x'], x)
                bounds['min_y'] = min(bounds['min_y'], y)
                bounds['max_x'] = max(bounds['max_x'], x)
                bounds['max_y'] = max(bounds['max_y'], y)
            
            entity_count = 0
            for entity in entities:
                if cancel_flag and cancel_flag():
                    return {'success': False, 'error': 'Cancelled'}
                try:
                    if entity.dxftype() == 'LINE':
                        s, e = entity.dxf.start, entity.dxf.end
                        ax.plot([s[0], e[0]], [s[1], e[1]], color=line_color, linewidth=self.config.dxf_linewidth)
                        update_bounds(s[0], s[1]); update_bounds(e[0], e[1])
                        entity_count += 1
                    elif entity.dxftype() == 'CIRCLE':
                        c, r = entity.dxf.center, entity.dxf.radius
                        ax.add_patch(plt.Circle((c[0], c[1]), r, fill=False, color=line_color, linewidth=self.config.dxf_linewidth))
                        update_bounds(c[0]-r, c[1]-r); update_bounds(c[0]+r, c[1]+r)
                        entity_count += 1
                    elif entity.dxftype() == 'ARC':
                        c, r = entity.dxf.center, entity.dxf.radius
                        angles = np.linspace(np.radians(entity.dxf.start_angle), np.radians(entity.dxf.end_angle), 50)
                        x, y = c[0] + r * np.cos(angles), c[1] + r * np.sin(angles)
                        ax.plot(x, y, color=line_color, linewidth=self.config.dxf_linewidth)
                        for xi, yi in zip(x, y): update_bounds(xi, yi)
                        entity_count += 1
                    elif entity.dxftype() == 'LWPOLYLINE':
                        points = list(entity.get_points())
                        if points:
                            x_coords, y_coords = [p[0] for p in points], [p[1] for p in points]
                            if entity.closed:
                                x_coords.append(x_coords[0]); y_coords.append(y_coords[0])
                            ax.plot(x_coords, y_coords, color=line_color, linewidth=self.config.dxf_linewidth)
                            for xi, yi in zip(x_coords, y_coords): update_bounds(xi, yi)
                            entity_count += 1
                except Exception as e:
                    logger.debug(f"Could not process {entity.dxftype()}: {e}")
            
            if entity_count == 0:
                raise ValueError("No renderable entities")
            
            m = self.config.dxf_margin
            ax.set_xlim(bounds['min_x']-m, bounds['max_x']+m)
            ax.set_ylim(bounds['min_y']-m, bounds['max_y']+m)
            ax.set_aspect('equal')
            
            fig.savefig(output_path, dpi=self.config.dxf_dpi, facecolor=bg_color, bbox_inches='tight', pad_inches=0)
            plt.close(fig)
            
            return {'success': True, 'output_path': output_path, 'entity_count': entity_count, 
                    'color_scheme': color_scheme, 'bounds': bounds}
        except Exception as e:
            logger.error(f"DXF conversion failed: {e}")
            return {'success': False, 'error': str(e)}


# =============================================================================
# IMAGE CLEANER
# =============================================================================

class ImageCleaner:
    def __init__(self, config: PipelineConfig):
        self.config = config
        
    def clean_image(self, input_path: str, output_path: str, cancel_flag=None) -> Dict[str, Any]:
        try:
            img = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"Could not load: {input_path}")
            
            if self.config.gaussian_blur_sigma > 0:
                img = cv2.GaussianBlur(img, (5, 5), self.config.gaussian_blur_sigma)
            
            if self.config.noise_removal:
                k = np.ones((self.config.morphology_kernel_size, self.config.morphology_kernel_size), np.uint8)
                img = cv2.morphologyEx(cv2.morphologyEx(img, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
            
            _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
            cv2.imwrite(output_path, binary)
            
            return {'success': True, 'output_path': output_path}
        except Exception as e:
            logger.error(f"Image cleanup failed: {e}")
            return {'success': False, 'error': str(e)}


# =============================================================================
# ADVANCED PATH PLANNER
# =============================================================================

class AdvancedPathPlanner:
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.map_loaded = False
        self.waypoints = []
        self.edge_segments = {}
        
    def load_map_and_waypoints(self, map_path: str, waypoints: List[Location]) -> bool:
        try:
            self.original_map = cv2.imread(map_path, cv2.IMREAD_GRAYSCALE)
            if self.original_map is None:
                raise ValueError(f"Could not load: {map_path}")
            
            self.height, self.width = self.original_map.shape
            self.waypoints = waypoints
            
            # Detect free space and create binary map
            white_px = np.sum(self.original_map > 200)
            black_px = np.sum(self.original_map < 50)
            
            if white_px > black_px:
                _, self.binary_map = cv2.threshold(self.original_map, 127, 255, cv2.THRESH_BINARY)
            else:
                _, self.binary_map = cv2.threshold(self.original_map, 127, 255, cv2.THRESH_BINARY_INV)
            
            self._create_safety_zones()
            
            self.grid_width = self.width // self.config.grid_size
            self.grid_height = self.height // self.config.grid_size
            self.occupancy_grid = self._create_occupancy_grid()
            self.penalty_grid = self._create_penalty_grid()
            self.distance_map = cv2.distanceTransform(self.binary_map.astype(np.uint8), cv2.DIST_L2, 5)
            
            self.map_loaded = True
            logger.info(f"Map loaded: {self.width}x{self.height}, Grid: {self.grid_width}x{self.grid_height}")
            return True
        except Exception as e:
            logger.error(f"Failed to load map: {e}")
            return False
    
    def _create_safety_zones(self):
        obstacles = cv2.bitwise_not(self.binary_map)
        k_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.config.danger_zone_kernel,)*2)
        k_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.config.caution_zone_kernel,)*2)
        k_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.config.safe_zone_kernel,)*2)
        self.danger_zone = cv2.bitwise_not(cv2.dilate(obstacles, k_d))
        self.caution_zone = cv2.bitwise_not(cv2.dilate(obstacles, k_c))
        self.safe_zone = cv2.bitwise_not(cv2.dilate(obstacles, k_s))
    
    def _create_occupancy_grid(self) -> np.ndarray:
        grid = np.zeros((self.grid_height, self.grid_width), dtype=bool)
        gs = self.config.grid_size
        for gy in range(self.grid_height):
            for gx in range(self.grid_width):
                region = self.binary_map[gy*gs:min((gy+1)*gs, self.height), gx*gs:min((gx+1)*gs, self.width)]
                grid[gy, gx] = (np.sum(region > 127) / region.size) > 0.7
        return grid
    
    def _create_penalty_grid(self) -> np.ndarray:
        penalty_grid = np.ones((self.grid_height, self.grid_width), dtype=float)
        gs = self.config.grid_size
        
        for gy in range(self.grid_height):
            for gx in range(self.grid_width):
                if not self.occupancy_grid[gy, gx]:
                    penalty_grid[gy, gx] = float('inf')
                else:
                    y_s, y_e = gy*gs, min((gy+1)*gs, self.height)
                    x_s, x_e = gx*gs, min((gx+1)*gs, self.width)
                    
                    penalty = 1.0
                    danger_r = self.danger_zone[y_s:y_e, x_s:x_e]
                    caution_r = self.caution_zone[y_s:y_e, x_s:x_e]
                    
                    if np.sum(danger_r == 0) / danger_r.size > 0.3:
                        penalty += self.config.wall_proximity_penalty
                    elif np.sum(caution_r == 0) / caution_r.size > 0.3:
                        penalty += self.config.caution_zone_penalty
                    
                    dist_r = self.distance_map[y_s:y_e, x_s:x_e]
                    if dist_r.size > 0:
                        avg_d = np.mean(dist_r)
                        if 20 < avg_d < 60:
                            penalty *= self.config.corridor_reward
                        elif avg_d > 100:
                            penalty *= 1.5
                    
                    penalty_grid[gy, gx] = max(penalty, 0.1)
        return penalty_grid
    
    def pixel_to_grid(self, pt):
        gx = max(0, min(int(pt[0] // self.config.grid_size), self.grid_width - 1))
        gy = max(0, min(int(pt[1] // self.config.grid_size), self.grid_height - 1))
        return (gx, gy)
    
    def grid_to_pixel(self, gpt):
        gs = self.config.grid_size
        return (gpt[0] * gs + gs // 2, gpt[1] * gs + gs // 2)
    
    def is_valid_grid_cell(self, gx, gy):
        return 0 <= gx < self.grid_width and 0 <= gy < self.grid_height and self.occupancy_grid[gy, gx]
    
    def manhattan_distance(self, p1, p2):
        return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])
    
    def a_star_with_penalties(self, start_grid, end_grid):
        if not self.is_valid_grid_cell(start_grid[0], start_grid[1]) or not self.is_valid_grid_cell(end_grid[0], end_grid[1]):
            return None
        
        open_set = [(0, start_grid)]
        heapq.heapify(open_set)
        came_from = {}
        g_score = {start_grid: 0}
        directions = [(1, 0), (0, 1), (-1, 0), (0, -1)]
        
        iterations = 0
        max_iter = self.grid_width * self.grid_height * 4
        
        while open_set and iterations < max_iter:
            iterations += 1
            current = heapq.heappop(open_set)[1]
            
            if current == end_grid:
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start_grid)
                return path[::-1]
            
            for dx, dy in directions:
                nb = (current[0] + dx, current[1] + dy)
                if not (0 <= nb[0] < self.grid_width and 0 <= nb[1] < self.grid_height):
                    continue
                if not self.occupancy_grid[nb[1], nb[0]]:
                    continue
                
                cost = self.penalty_grid[nb[1], nb[0]]
                if cost == float('inf'):
                    continue
                
                turn_pen = 0
                if self.config.use_penalties and current in came_from:
                    prev = came_from[current]
                    if (current[0]-prev[0], current[1]-prev[1]) != (dx, dy):
                        turn_pen = self.config.turn_penalty
                
                tent_g = g_score[current] + cost + turn_pen
                
                if nb not in g_score or tent_g < g_score[nb]:
                    came_from[nb] = current
                    g_score[nb] = tent_g
                    f = tent_g + self.manhattan_distance(nb, end_grid) * 1.1
                    heapq.heappush(open_set, (f, nb))
        
        return None
    
    def generate_bezier_curve(self, p0, p1, p2, n=10):
        t = np.linspace(0, 1, n)
        return [(int((1-ti)**2*p0[0] + 2*(1-ti)*ti*p1[0] + ti**2*p2[0]),
                 int((1-ti)**2*p0[1] + 2*(1-ti)*ti*p1[1] + ti**2*p2[1])) for ti in t]
    
    def smooth_manhattan_path(self, wps, turn_radius=None):
        if turn_radius is None:
            turn_radius = self.config.turn_radius
        if len(wps) < 3:
            return wps
        
        smooth = []
        for i in range(len(wps)):
            if i == 0:
                smooth.append(wps[i])
            elif i == len(wps) - 1:
                if smooth:
                    last, end = smooth[-1], wps[i]
                    d = math.sqrt((end[0]-last[0])**2 + (end[1]-last[1])**2)
                    if d > 5:
                        for t in range(1, max(2, int(d/20))):
                            r = t / max(2, int(d/20))
                            smooth.append((int(last[0]+(end[0]-last[0])*r), int(last[1]+(end[1]-last[1])*r)))
                smooth.append(wps[i])
            else:
                prev, curr, nxt = wps[i-1], wps[i], wps[i+1]
                d_in = (curr[0]-prev[0], curr[1]-prev[1])
                d_out = (nxt[0]-curr[0], nxt[1]-curr[1])
                l_in = math.sqrt(d_in[0]**2 + d_in[1]**2)
                l_out = math.sqrt(d_out[0]**2 + d_out[1]**2)
                
                if l_in > 0 and l_out > 0:
                    d_in_n = (d_in[0]/l_in, d_in[1]/l_in)
                    d_out_n = (d_out[0]/l_out, d_out[1]/l_out)
                    off_in = min(turn_radius, l_in * 0.3)
                    off_out = min(turn_radius, l_out * 0.3)
                    p0 = (curr[0] - d_in_n[0]*off_in, curr[1] - d_in_n[1]*off_in)
                    p2 = (curr[0] + d_out_n[0]*off_out, curr[1] + d_out_n[1]*off_out)
                    
                    if smooth:
                        last = smooth[-1]
                        d = math.sqrt((p0[0]-last[0])**2 + (p0[1]-last[1])**2)
                        if d > 5:
                            for t in range(1, max(2, int(d/20))):
                                r = t / max(2, int(d/20))
                                smooth.append((int(last[0]+(p0[0]-last[0])*r), int(last[1]+(p0[1]-last[1])*r)))
                    
                    smooth.extend(self.generate_bezier_curve(p0, curr, p2, 8))
                else:
                    smooth.append(curr)
        return smooth
    
    def simplify_path(self, grid_path):
        if len(grid_path) < 3:
            return grid_path
        wps = [grid_path[0]]
        for i in range(1, len(grid_path) - 1):
            p, c, n = grid_path[i-1], grid_path[i], grid_path[i+1]
            if (c[0]-p[0], c[1]-p[1]) != (n[0]-c[0], n[1]-c[1]):
                wps.append(c)
        wps.append(grid_path[-1])
        return wps
    
    def plan_single_path(self, start_wp, end_wp):
        if not self.map_loaded:
            return None
        s_pos = (start_wp.Pose.Position.X, start_wp.Pose.Position.Y)
        e_pos = (end_wp.Pose.Position.X, end_wp.Pose.Position.Y)
        grid_path = self.a_star_with_penalties(self.pixel_to_grid(s_pos), self.pixel_to_grid(e_pos))
        if grid_path is None:
            return None
        simplified = self.simplify_path(grid_path)
        pixel_wps = [self.grid_to_pixel(gp) for gp in simplified]
        return self.smooth_manhattan_path(pixel_wps) if self.config.path_smoothing else pixel_wps
    
    def optimize_waypoint_order(self, wps):
        if len(wps) <= 2:
            return wps
        remaining = wps.copy()
        ordered = [remaining.pop(0)]
        while remaining:
            last_pos = (ordered[-1].Pose.Position.X, ordered[-1].Pose.Position.Y)
            min_d, idx = float('inf'), 0
            for i, wp in enumerate(remaining):
                d = math.sqrt((wp.Pose.Position.X-last_pos[0])**2 + (wp.Pose.Position.Y-last_pos[1])**2)
                if d < min_d:
                    min_d, idx = d, i
            ordered.append(remaining.pop(idx))
        return ordered
    
    def detect_edge_types(self, path):
        if len(path) < 2:
            return []
        segments = []
        curr_ori = 0.0
        for i in range(len(path) - 1):
            c, n = path[i], path[i + 1]
            dx, dy = n[0] - c[0], n[1] - c[1]
            tgt_ori = math.atan2(dy, dx)
            angle_diff = min(abs(math.degrees(tgt_ori - curr_ori)), 360 - abs(math.degrees(tgt_ori - curr_ori)))
            
            if angle_diff > self.config.pivot_threshold:
                segments.append(EdgeSegment(EdgeType.PIVOT, c, c, curr_ori, tgt_ori, pivot_angle=math.radians(angle_diff)))
                segments.append(EdgeSegment(EdgeType.STRAIGHT_LINE, c, n, tgt_ori, tgt_ori, allow_rotation_during_movement=False))
            elif angle_diff > self.config.smooth_turn_threshold:
                cp = (c[0] + dx * 0.7, c[1] + dy * 0.7)
                segments.append(EdgeSegment(EdgeType.BEZIER_CURVE, c, n, curr_ori, tgt_ori, control_points=[cp]))
            else:
                segments.append(EdgeSegment(EdgeType.STRAIGHT_LINE, c, n, curr_ori, tgt_ori, allow_rotation_during_movement=True))
            curr_ori = tgt_ori
        return segments


# =============================================================================
# WAYPOINT MANAGER
# =============================================================================

class WaypointManager:
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.waypoints = []
        self.path_segments = []
        self.edge_segments = {}
        
    def load_waypoints_from_pickle(self, path: str) -> bool:
        try:
            with open(path, 'rb') as f:
                data = pickle.load(f)
            self.waypoints = []
            for wp in data:
                pos = Position(X=float(wp['x']), Y=float(wp['y']), Z=0.0)
                pose = Pose(Position=pos, Theta=wp.get('orientation', 0.0))
                self.waypoints.append(Location(ID=wp['id'], Name=wp['name'], Pose=pose,
                    waypoint_type=wp.get('type', 'station'), dwell_time=wp.get('dwell_time', 0.0)))
            return True
        except Exception as e:
            logger.error(f"Failed to load waypoints: {e}")
            return False
    
    def set_path_segments(self, segs):
        self.path_segments = segs
        
    def set_edge_segments(self, segs):
        self.edge_segments = segs
    
    def export_waypoints_json(self, output_path: str) -> Dict[str, Any]:
        try:
            use_m = self.config.coordinate_system == "meters"
            scale = self.config.coordinate_scale_factor / self.config.pixels_per_meter if use_m else self.config.coordinate_scale_factor
            
            locs = [{"__typename": "Edge", "ID": wp.ID, "Name": wp.Name, "Type": wp.waypoint_type, "DwellTime": wp.dwell_time,
                "Pose": {"Position": {"X": wp.Pose.Position.X*scale, "Y": wp.Pose.Position.Y*scale, "Z": 0.0}, "Theta": wp.Pose.Theta}}
                for wp in self.waypoints]
            
            edges = []
            for i, seg in enumerate(self.path_segments):
                if len(seg) >= 3:
                    s_id, e_id, path = seg[:3]
                    pts = [{"X": p[0]*scale, "Y": p[1]*scale, "Z": 0.0} for p in path]
                    edge = {"ID": f"Edge_{i+1}", "Name": f"{s_id} to {e_id}", "wpBegin": s_id, "wpEnd": e_id,
                        "PathData": {"PathPoints": pts, "TotalPoints": len(pts), "DistanceUnit": "meters" if use_m else "pixels"}}
                    if (s_id, e_id) in self.edge_segments:
                        edge["EdgeSegments"] = [s.to_dict() for s in self.edge_segments[(s_id, e_id)]]
                    edges.append(edge)
            
            output = {
                "MapMetadata": {"PixelsPerMeter": self.config.pixels_per_meter, "CoordinateSystem": self.config.coordinate_system,
                    "GridSize": self.config.grid_size, "Version": "4.0"},
                "Locations": locs, "Edges": edges,
                "NavigationSettings": {"ManhattanStyle": self.config.manhattan_style, "PathSmoothing": self.config.path_smoothing,
                    "TurnRadius": self.config.turn_radius, "RobotSpeed": self.config.robot_speed, "SafetyMargin": self.config.safety_margin}
            }
            
            with open(output_path, 'w') as f:
                json.dump(output, f, indent=2)
            return {'success': True, 'output_path': output_path}
        except Exception as e:
            logger.error(f"JSON export failed: {e}")
            return {'success': False, 'error': str(e)}


# =============================================================================
# AMR SIMULATOR
# =============================================================================

class AMRSimulator:
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.position = None
        self.orientation = 0.0
        self.path = []
        self.path_index = 0
        self.state = RobotState.IDLE
        
    def set_path(self, path):
        self.path = path
        self.path_index = 0
        if path:
            self.position = list(path[0])
            self.state = RobotState.IDLE
    
    def start(self):
        if self.path:
            self.state = RobotState.MOVING
            
    def stop(self):
        self.state = RobotState.PAUSED
        
    def reset(self):
        self.path_index = 0
        if self.path:
            self.position = list(self.path[0])
        self.state = RobotState.IDLE
    
    def update(self, dt: float) -> bool:
        if self.state != RobotState.MOVING or not self.path or self.path_index >= len(self.path) - 1:
            if self.path_index >= len(self.path) - 1:
                self.state = RobotState.COMPLETED
            return False
        
        tgt = self.path[self.path_index + 1]
        dx, dy = tgt[0] - self.position[0], tgt[1] - self.position[1]
        dist = math.sqrt(dx*dx + dy*dy)
        
        if dist > 0:
            self.orientation = math.atan2(dy, dx)
        
        step = self.config.robot_speed * dt
        if step >= dist:
            self.position = list(tgt)
            self.path_index += 1
        else:
            r = step / dist
            self.position[0] += dx * r
            self.position[1] += dy * r
        return True


# =============================================================================
# INTERACTIVE WAYPOINT PLACER
# =============================================================================

class InteractiveWaypointPlacer:
    COLORS = {'station': '#FFD700', 'pickup': '#FF8C00', 'dropoff': '#FF00FF', 
              'charging': '#00BFFF', 'junction': '#00FF00', 'room': '#228B22'}
    PREFIXES = {'station': 'WP', 'pickup': 'PU', 'dropoff': 'DO', 
                'charging': 'CH', 'junction': 'JN', 'room': 'RM'}
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.waypoints = []
        self.current_type = 'station'
        self.counter = {k: 0 for k in self.COLORS}
        self.danger_zone = None
        
    def load_map(self, path: str) -> bool:
        try:
            self.original_map = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if self.original_map is None:
                return False
            self.height, self.width = self.original_map.shape
            _, binary = cv2.threshold(self.original_map, 127, 255, cv2.THRESH_BINARY)
            white_px = np.sum(self.original_map > 200)
            self.binary_map = binary if white_px > np.sum(self.original_map < 50) else cv2.bitwise_not(binary)
            obstacles = cv2.bitwise_not(self.binary_map)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            self.danger_zone = cv2.bitwise_not(cv2.dilate(obstacles, kernel))
            return True
        except Exception as e:
            logger.error(f"Failed to load map: {e}")
            return False
    
    def is_valid_position(self, x, y):
        return 0 <= x < self.width and 0 <= y < self.height and self.danger_zone[int(y), int(x)] > 0
    
    def add_waypoint(self, x, y):
        if not self.is_valid_position(int(x), int(y)):
            return None
        self.counter[self.current_type] += 1
        cnt = self.counter[self.current_type]
        wp = {'id': f"{self.PREFIXES[self.current_type]}{cnt}", 'name': f"{self.current_type.title()} {cnt}",
              'type': self.current_type, 'x': x, 'y': y, 
              'grid': (int(x // self.config.grid_size), int(y // self.config.grid_size)), 
              'dwell_time': 2.0, 'orientation': 0.0}
        self.waypoints.append(wp)
        return wp
    
    def remove_last_waypoint(self):
        if self.waypoints:
            wp = self.waypoints.pop()
            self.counter[wp['type']] -= 1
            return True
        return False
    
    def clear_waypoints(self):
        self.waypoints = []
        self.counter = {k: 0 for k in self.COLORS}
    
    def save_waypoints(self, path='waypoints.pkl'):
        try:
            with open(path, 'wb') as f:
                pickle.dump(self.waypoints, f)
            with open(path.replace('.pkl', '.json'), 'w') as f:
                json.dump(self.waypoints, f, indent=2)
            return True
        except Exception as e:
            logger.error(f"Failed to save: {e}")
            return False


# =============================================================================
# MAIN GUI APPLICATION
# =============================================================================

class AMRPipelineGUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("AMR Preprocessing Pipeline v5.0")
        self.root.geometry("1500x950")
        
        # Theme and undo managers
        self.theme_manager = ThemeManager()
        self.undo_manager = UndoManager()
        
        self.state = PipelineState()
        self.config = self.state.config
        self.dxf_converter = DXFConverter(self.config)
        self.image_cleaner = ImageCleaner(self.config)
        self.waypoint_manager = WaypointManager(self.config)
        self.path_planner = AdvancedPathPlanner(self.config)
        self.simulator = AMRSimulator(self.config)
        self.waypoint_placer = InteractiveWaypointPlacer(self.config)
        
        self.input_file = None
        self.working_dir = Path("./amr_pipeline_output")
        self.working_dir.mkdir(exist_ok=True)
        
        # Project management
        self.project_file = None
        self.recent_files: List[str] = []
        self._load_recent_files()
        
        self.path_segments = []
        self.current_path = []
        self.simulation_running = False
        self.animation_id = None
        self.waypoint_placement_active = False
        
        # Simulation controls
        self.simulation_speed = 1.0
        self.loop_simulation = False
        
        # Map editor mode
        self.map_edit_mode = None  # 'draw' or 'erase'
        self.brush_size = 10
        
        # Mouse tracking for status bar
        self.mouse_x = 0
        self.mouse_y = 0
        
        self._create_menu()
        self._create_layout()
        self._setup_keyboard_shortcuts()
        self._apply_theme()
    
    def _setup_keyboard_shortcuts(self):
        """Setup keyboard shortcuts for common operations."""
        self.root.bind('<Control-z>', lambda e: self._undo())
        self.root.bind('<Control-y>', lambda e: self._redo())
        self.root.bind('<Control-Shift-Z>', lambda e: self._redo())
        self.root.bind('<Control-s>', lambda e: self._save_project())
        self.root.bind('<Control-o>', lambda e: self._load_project())
        self.root.bind('<Control-e>', lambda e: self._export_json())
        self.root.bind('<Delete>', lambda e: self._delete_selected_waypoint())
        self.root.bind('<space>', lambda e: self._toggle_simulation())
        self.root.bind('<Escape>', lambda e: self._cancel_operation())
        self.root.bind('<Control-plus>', lambda e: self._zoom_in())
        self.root.bind('<Control-minus>', lambda e: self._zoom_out())
        self.root.bind('<Control-0>', lambda e: self._zoom_reset())
    
    def _apply_theme(self):
        """Apply current theme to the application."""
        colors = self.theme_manager.get_colors()
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure ttk styles
        style.configure('TFrame', background=colors['bg'])
        style.configure('TLabel', background=colors['bg'], foreground=colors['fg'])
        style.configure('TButton', background=colors['button_bg'], foreground=colors['button_fg'])
        style.configure('TNotebook', background=colors['bg'])
        style.configure('TNotebook.Tab', background=colors['panel_bg'], foreground=colors['fg'], padding=[10, 5])
        style.map('TNotebook.Tab', background=[('selected', colors['accent'])])
        style.configure('TLabelframe', background=colors['bg'], foreground=colors['fg'])
        style.configure('TLabelframe.Label', background=colors['bg'], foreground=colors['fg'])
        style.configure('TRadiobutton', background=colors['bg'], foreground=colors['fg'])
        style.configure('TCheckbutton', background=colors['bg'], foreground=colors['fg'])
        style.configure('TSpinbox', fieldbackground=colors['panel_bg'], foreground=colors['fg'])
        style.configure('TEntry', fieldbackground=colors['panel_bg'], foreground=colors['fg'])
        
        # Configure root and matplotlib
        self.root.configure(bg=colors['bg'])
        if hasattr(self, 'fig'):
            self.fig.set_facecolor(colors['map_bg'])
            self.ax.set_facecolor(colors['map_bg'])
            self.canvas.draw()
    
    def _load_recent_files(self):
        """Load recent files list from config."""
        recent_path = self.working_dir / 'recent_files.json'
        if recent_path.exists():
            try:
                with open(recent_path) as f:
                    self.recent_files = json.load(f)[:10]
            except:
                self.recent_files = []
    
    def _save_recent_files(self):
        """Save recent files list to config."""
        try:
            with open(self.working_dir / 'recent_files.json', 'w') as f:
                json.dump(self.recent_files[:10], f)
        except:
            pass
    
    def _add_recent_file(self, path: str):
        """Add a file to the recent files list."""
        if path in self.recent_files:
            self.recent_files.remove(path)
        self.recent_files.insert(0, path)
        self.recent_files = self.recent_files[:10]
        self._save_recent_files()
        self._update_recent_menu()
    
    def _create_menu(self):
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        colors = self.theme_manager.get_colors()
        
        # File menu
        file_menu = tk.Menu(menubar, tearoff=0, bg=colors['panel_bg'], fg=colors['fg'])
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="New Project", command=self._new_project, accelerator="Ctrl+N")
        file_menu.add_command(label="Open Project...", command=self._load_project, accelerator="Ctrl+O")
        file_menu.add_command(label="Save Project", command=self._save_project, accelerator="Ctrl+S")
        file_menu.add_command(label="Save Project As...", command=self._save_project_as)
        file_menu.add_separator()
        
        # Recent files submenu
        self.recent_menu = tk.Menu(file_menu, tearoff=0, bg=colors['panel_bg'], fg=colors['fg'])
        file_menu.add_cascade(label="Recent Projects", menu=self.recent_menu)
        self._update_recent_menu()
        file_menu.add_separator()
        
        file_menu.add_command(label="Open DXF...", command=self._select_dxf)
        file_menu.add_command(label="Open Image...", command=self._select_image)
        file_menu.add_separator()
        file_menu.add_command(label="Import JSON...", command=self._import_json)
        file_menu.add_command(label="Export JSON...", command=self._export_json, accelerator="Ctrl+E")
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)
        
        # Edit menu
        edit_menu = tk.Menu(menubar, tearoff=0, bg=colors['panel_bg'], fg=colors['fg'])
        menubar.add_cascade(label="Edit", menu=edit_menu)
        edit_menu.add_command(label="Undo", command=self._undo, accelerator="Ctrl+Z")
        edit_menu.add_command(label="Redo", command=self._redo, accelerator="Ctrl+Y")
        edit_menu.add_separator()
        edit_menu.add_command(label="Delete Selected Waypoint", command=self._delete_selected_waypoint, accelerator="Del")
        edit_menu.add_command(label="Clear All Waypoints", command=self._clear_wps)
        edit_menu.add_separator()
        edit_menu.add_command(label="Select All Waypoints", command=self._select_all_waypoints)
        
        # View menu
        view_menu = tk.Menu(menubar, tearoff=0, bg=colors['panel_bg'], fg=colors['fg'])
        menubar.add_cascade(label="View", menu=view_menu)
        view_menu.add_command(label="Toggle Theme", command=self._toggle_theme, accelerator="F11")
        view_menu.add_separator()
        view_menu.add_command(label="Zoom In", command=self._zoom_in, accelerator="Ctrl++")
        view_menu.add_command(label="Zoom Out", command=self._zoom_out, accelerator="Ctrl+-")
        view_menu.add_command(label="Reset Zoom", command=self._zoom_reset, accelerator="Ctrl+0")
        view_menu.add_separator()
        view_menu.add_command(label="Show Grid", command=self._toggle_grid)
        view_menu.add_command(label="Show Danger Zones", command=self._toggle_danger_zones)
        
        # Tools menu
        tools_menu = tk.Menu(menubar, tearoff=0, bg=colors['panel_bg'], fg=colors['fg'])
        menubar.add_cascade(label="Tools", menu=tools_menu)
        tools_menu.add_command(label="Plan Mission", command=self._plan_mission)
        tools_menu.add_separator()
        
        # Map Editor submenu
        map_editor_menu = tk.Menu(tools_menu, tearoff=0, bg=colors['panel_bg'], fg=colors['fg'])
        tools_menu.add_cascade(label="Map Editor", menu=map_editor_menu)
        map_editor_menu.add_command(label="Draw Obstacle Mode", command=lambda: self._set_map_edit_mode('draw'))
        map_editor_menu.add_command(label="Erase Obstacle Mode", command=lambda: self._set_map_edit_mode('erase'))
        map_editor_menu.add_command(label="Exit Edit Mode", command=lambda: self._set_map_edit_mode(None))
        
        tools_menu.add_separator()
        tools_menu.add_command(label="Debug Map", command=self._debug_map)
        tools_menu.add_command(label="Export Path Statistics", command=self._export_path_stats)
        
        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0, bg=colors['panel_bg'], fg=colors['fg'])
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="Keyboard Shortcuts", command=self._show_shortcuts)
        help_menu.add_command(label="About", command=self._show_about)
    
    def _update_recent_menu(self):
        """Update the recent files menu."""
        if not hasattr(self, 'recent_menu'):
            return
        self.recent_menu.delete(0, tk.END)
        for path in self.recent_files[:10]:
            if Path(path).exists():
                self.recent_menu.add_command(
                    label=Path(path).name,
                    command=lambda p=path: self._open_recent_project(p)
                )
    
    def _create_layout(self):
        paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        left = ttk.Frame(paned, width=350)
        paned.add(left, weight=0)
        right = ttk.Frame(paned)
        paned.add(right, weight=1)
        
        self.notebook = ttk.Notebook(left)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        self._create_pipeline_tab()
        self._create_waypoints_tab()
        self._create_settings_tab()
        self._create_preview(right)
        
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W).pack(side=tk.BOTTOM, fill=tk.X)
    
    def _create_pipeline_tab(self):
        frame = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(frame, text="Pipeline")
        
        file_frame = ttk.LabelFrame(frame, text="Input File", padding=10)
        file_frame.pack(fill=tk.X, pady=5)
        self.file_label = ttk.Label(file_frame, text="No file selected")
        self.file_label.pack(fill=tk.X)
        
        btn_frame = ttk.Frame(file_frame)
        btn_frame.pack(fill=tk.X, pady=5)
        ttk.Button(btn_frame, text="Select DXF", command=self._select_dxf).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Select Image", command=self._select_image).pack(side=tk.LEFT, padx=2)
        
        stages_frame = ttk.LabelFrame(frame, text="Pipeline Stages", padding=10)
        stages_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.stage_vars = {}
        stages = [("DXF Conversion", PipelineStage.DXF_CONVERSION), ("Image Cleanup", PipelineStage.IMAGE_CLEANUP),
                  ("Waypoint Placement", PipelineStage.WAYPOINT_PLACEMENT), ("Path Planning", PipelineStage.PATH_PLANNING)]
        
        for name, stage in stages:
            f = ttk.Frame(stages_frame)
            f.pack(fill=tk.X, pady=2)
            var = tk.BooleanVar(value=False)
            self.stage_vars[stage] = var
            ttk.Checkbutton(f, text=name, variable=var, state='disabled').pack(side=tk.LEFT)
            ttk.Button(f, text="Run", width=8, command=lambda s=stage: self._run_stage(s)).pack(side=tk.RIGHT)
        
        ttk.Button(stages_frame, text="Run All", command=self._run_all).pack(fill=tk.X, pady=10)
        
        results_frame = ttk.LabelFrame(frame, text="Results", padding=5)
        results_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        self.results_text = tk.Text(results_frame, height=8, wrap=tk.WORD)
        self.results_text.pack(fill=tk.BOTH, expand=True)
    
    def _create_waypoints_tab(self):
        frame = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(frame, text="Waypoints")
        
        type_frame = ttk.LabelFrame(frame, text="Waypoint Type", padding=10)
        type_frame.pack(fill=tk.X, pady=5)
        self.wp_type_var = tk.StringVar(value='station')
        for t in ['station', 'pickup', 'dropoff', 'charging', 'junction', 'room']:
            ttk.Radiobutton(type_frame, text=t.title(), variable=self.wp_type_var, value=t,
                          command=self._update_wp_type).pack(anchor=tk.W)
        
        list_frame = ttk.LabelFrame(frame, text="Placed Waypoints", padding=10)
        list_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        self.wp_listbox = tk.Listbox(list_frame, height=8)
        self.wp_listbox.pack(fill=tk.BOTH, expand=True)
        
        ctrl = ttk.Frame(frame)
        ctrl.pack(fill=tk.X, pady=5)
        ttk.Button(ctrl, text="Undo", command=self._undo_wp).pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl, text="Clear", command=self._clear_wps).pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl, text="Save", command=self._save_wps).pack(side=tk.RIGHT, padx=2)
        
        mission_frame = ttk.LabelFrame(frame, text="Mission Mode", padding=10)
        mission_frame.pack(fill=tk.X, pady=5)
        self.mission_var = tk.StringVar(value='single')
        for t, v in [("Single Path", 'single'), ("Visit All", 'visit_all'), ("Optimized", 'optimized')]:
            ttk.Radiobutton(mission_frame, text=t, variable=self.mission_var, value=v).pack(anchor=tk.W)
        ttk.Button(mission_frame, text="Plan Mission", command=self._plan_mission).pack(fill=tk.X, pady=5)
    
    def _create_settings_tab(self):
        frame = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(frame, text="Settings")
        
        pp = ttk.LabelFrame(frame, text="Path Planning", padding=10)
        pp.pack(fill=tk.X, pady=5)
        
        ttk.Label(pp, text="Grid Size:").grid(row=0, column=0, sticky=tk.W)
        self.grid_size_var = tk.IntVar(value=self.config.grid_size)
        ttk.Spinbox(pp, from_=5, to=50, textvariable=self.grid_size_var, width=10).grid(row=0, column=1)
        
        ttk.Label(pp, text="Turn Radius:").grid(row=1, column=0, sticky=tk.W)
        self.turn_radius_var = tk.IntVar(value=self.config.turn_radius)
        ttk.Spinbox(pp, from_=10, to=100, textvariable=self.turn_radius_var, width=10).grid(row=1, column=1)
        
        self.smoothing_var = tk.BooleanVar(value=self.config.path_smoothing)
        ttk.Checkbutton(pp, text="Path Smoothing", variable=self.smoothing_var).grid(row=2, column=0, columnspan=2, sticky=tk.W)
        
        coord = ttk.LabelFrame(frame, text="Coordinates", padding=10)
        coord.pack(fill=tk.X, pady=5)
        ttk.Label(coord, text="Pixels/Meter:").grid(row=0, column=0, sticky=tk.W)
        self.ppm_var = tk.DoubleVar(value=self.config.pixels_per_meter)
        ttk.Spinbox(coord, from_=10, to=200, textvariable=self.ppm_var, width=10).grid(row=0, column=1)
        
        self.coord_var = tk.StringVar(value=self.config.coordinate_system)
        ttk.Radiobutton(coord, text="Pixels", variable=self.coord_var, value="pixels").grid(row=1, column=0)
        ttk.Radiobutton(coord, text="Meters", variable=self.coord_var, value="meters").grid(row=1, column=1)
        
        ttk.Button(frame, text="Apply Settings", command=self._apply_settings).pack(fill=tk.X, pady=10)
    
    def _create_preview(self, parent):
        preview = ttk.LabelFrame(parent, text="Map Preview", padding=5)
        preview.pack(fill=tk.BOTH, expand=True)
        
        # Apply theme colors to figure
        colors = self.theme_manager.get_colors()
        self.fig = Figure(figsize=(8, 8), dpi=100, facecolor=colors['map_bg'])
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor(colors['map_bg'])
        self.ax.set_aspect('equal')
        
        # Canvas frame to hold canvas and toolbar
        canvas_frame = ttk.Frame(preview)
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=canvas_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Navigation toolbar for zoom and pan
        toolbar_frame = ttk.Frame(preview)
        toolbar_frame.pack(fill=tk.X)
        self.nav_toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        self.nav_toolbar.update()
        
        # Mouse event connections
        self.canvas.mpl_connect('button_press_event', self._on_click)
        self.canvas.mpl_connect('motion_notify_event', self._on_mouse_move)
        self.canvas.mpl_connect('button_release_event', self._on_mouse_release)
        
        # Simulation controls frame
        sim_frame = ttk.LabelFrame(preview, text="Simulation Controls", padding=5)
        sim_frame.pack(fill=tk.X, pady=5)
        
        # Top row: playback buttons
        btn_row = ttk.Frame(sim_frame)
        btn_row.pack(fill=tk.X, pady=2)
        ttk.Button(btn_row, text="▶ Play", command=self._run_sim, width=8).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row, text="⏸ Pause", command=self._pause_sim, width=8).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row, text="⏹ Stop", command=self._stop_sim, width=8).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row, text="🔄 Reset", command=self._reset_sim, width=8).pack(side=tk.LEFT, padx=2)
        
        # Loop toggle
        self.loop_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(btn_row, text="Loop", variable=self.loop_var, 
                       command=self._toggle_loop).pack(side=tk.RIGHT, padx=5)
        
        # Bottom row: speed control
        speed_row = ttk.Frame(sim_frame)
        speed_row.pack(fill=tk.X, pady=2)
        ttk.Label(speed_row, text="Speed:").pack(side=tk.LEFT, padx=2)
        self.speed_var = tk.DoubleVar(value=1.0)
        self.speed_slider = ttk.Scale(speed_row, from_=0.1, to=5.0, variable=self.speed_var,
                                      orient=tk.HORIZONTAL, length=150, command=self._update_speed)
        self.speed_slider.pack(side=tk.LEFT, padx=5)
        self.speed_label = ttk.Label(speed_row, text="1.0x")
        self.speed_label.pack(side=tk.LEFT)
        
        # Progress indicator
        ttk.Label(speed_row, text="Progress:").pack(side=tk.LEFT, padx=(20, 2))
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(speed_row, variable=self.progress_var, 
                                           maximum=100, length=100, mode='determinate')
        self.progress_bar.pack(side=tk.LEFT, padx=5)
        
        # Enhanced status bar with coordinates
        self._create_status_bar()
    
    def _create_status_bar(self):
        """Create enhanced status bar with multiple sections."""
        status_frame = ttk.Frame(self.root)
        status_frame.pack(side=tk.BOTTOM, fill=tk.X)
        
        # Main status message
        self.status_var = tk.StringVar(value="Ready")
        status_label = ttk.Label(status_frame, textvariable=self.status_var, 
                                relief=tk.SUNKEN, anchor=tk.W, padding=(5, 2))
        status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        # Coordinate display
        self.coord_var = tk.StringVar(value="X: -- Y: --")
        coord_label = ttk.Label(status_frame, textvariable=self.coord_var,
                               relief=tk.SUNKEN, width=20, anchor=tk.CENTER, padding=(5, 2))
        coord_label.pack(side=tk.LEFT)
        
        # Metric coordinate display
        self.metric_var = tk.StringVar(value="-- m, -- m")
        metric_label = ttk.Label(status_frame, textvariable=self.metric_var,
                                relief=tk.SUNKEN, width=15, anchor=tk.CENTER, padding=(5, 2))
        metric_label.pack(side=tk.LEFT)
        
        # Mode indicator
        self.mode_var = tk.StringVar(value="Navigate")
        mode_label = ttk.Label(status_frame, textvariable=self.mode_var,
                              relief=tk.SUNKEN, width=12, anchor=tk.CENTER, padding=(5, 2))
        mode_label.pack(side=tk.LEFT)
        
        # Waypoint count
        self.wp_count_var = tk.StringVar(value="WP: 0")
        wp_label = ttk.Label(status_frame, textvariable=self.wp_count_var,
                            relief=tk.SUNKEN, width=8, anchor=tk.CENTER, padding=(5, 2))
        wp_label.pack(side=tk.LEFT)
    
    def _on_mouse_move(self, event):
        """Handle mouse movement for coordinate display."""
        if event.xdata is not None and event.ydata is not None:
            self.mouse_x = event.xdata
            self.mouse_y = event.ydata
            self.coord_var.set(f"X: {int(event.xdata)} Y: {int(event.ydata)}")
            
            # Convert to meters
            meters_x = event.xdata / self.config.pixels_per_meter
            meters_y = event.ydata / self.config.pixels_per_meter
            self.metric_var.set(f"{meters_x:.2f}m, {meters_y:.2f}m")
        else:
            self.coord_var.set("X: -- Y: --")
            self.metric_var.set("-- m, -- m")
    
    def _on_mouse_release(self, event):
        """Handle mouse release for drag operations."""
        pass  # For future waypoint drag-and-drop
    
    def _update_speed(self, value=None):
        """Update simulation speed."""
        self.simulation_speed = self.speed_var.get()
        self.speed_label.config(text=f"{self.simulation_speed:.1f}x")
    
    def _toggle_loop(self):
        """Toggle loop simulation mode."""
        self.loop_simulation = self.loop_var.get()
    
    def _select_dxf(self):
        path = filedialog.askopenfilename(filetypes=[("DXF", "*.dxf")])
        if path:
            self.input_file = path
            self.file_label.config(text=Path(path).name)
    
    def _select_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp")])
        if path:
            self.input_file = path
            self.file_label.config(text=Path(path).name)
            self.state.set_stage_complete(PipelineStage.DXF_CONVERSION, {'output_path': path})
            self._update_preview(path)
    
    def _run_stage(self, stage):
        try:
            self.status_var.set(f"Running {stage.value}...")
            self.root.update_idletasks()
            
            if stage == PipelineStage.DXF_CONVERSION:
                if not self.input_file or not self.input_file.endswith('.dxf'):
                    messagebox.showerror("Error", "Select a DXF file first")
                    return
                out = str(self.working_dir / "converted.png")
                result = self.dxf_converter.convert_dxf_to_png(self.input_file, out)
                if result['success']:
                    self.state.set_stage_complete(stage, result)
                    self.stage_vars[stage].set(True)
                    self._update_preview(out)
                    self._log(f"DXF converted: {result['entity_count']} entities")
                    
            elif stage == PipelineStage.IMAGE_CLEANUP:
                if PipelineStage.DXF_CONVERSION not in self.state.completed_stages:
                    messagebox.showerror("Error", "Run DXF conversion first")
                    return
                inp = self.state.data['dxf_conversion']['output_path']
                out = str(self.working_dir / "cleaned.png")
                result = self.image_cleaner.clean_image(inp, out)
                if result['success']:
                    self.state.set_stage_complete(stage, result)
                    self.stage_vars[stage].set(True)
                    self._update_preview(out)
                    self._log("Image cleanup complete")
                    
            elif stage == PipelineStage.WAYPOINT_PLACEMENT:
                if PipelineStage.IMAGE_CLEANUP not in self.state.completed_stages:
                    messagebox.showerror("Error", "Run image cleanup first")
                    return
                map_path = self.state.data['image_cleanup']['output_path']
                if self.waypoint_placer.load_map(map_path):
                    self.waypoint_placement_active = True
                    self._update_preview(map_path)
                    self._log("Click on map to place waypoints")
                    self.state.set_stage_complete(stage, {})
                    self.stage_vars[stage].set(True)
                    
            elif stage == PipelineStage.PATH_PLANNING:
                self._plan_mission()
            
            self.status_var.set("Ready")
        except Exception as e:
            logger.error(f"Stage failed: {e}")
            self._log(f"Error: {e}")
    
    def _run_all(self):
        for stage in [PipelineStage.DXF_CONVERSION, PipelineStage.IMAGE_CLEANUP, PipelineStage.WAYPOINT_PLACEMENT]:
            if stage not in self.state.completed_stages:
                self._run_stage(stage)
    
    def _on_click(self, event):
        if not self.waypoint_placement_active or event.xdata is None:
            return
        self.waypoint_placer.current_type = self.wp_type_var.get()
        wp = self.waypoint_placer.add_waypoint(event.xdata, event.ydata)
        if wp:
            self.wp_listbox.insert(tk.END, f"{wp['id']}: {wp['name']}")
            self._update_wp_display()
            self._log(f"Added: {wp['id']}")
        else:
            self._log("Invalid position")
    
    def _update_wp_type(self):
        self.waypoint_placer.current_type = self.wp_type_var.get()
    
    def _undo_wp(self):
        if self.waypoint_placer.remove_last_waypoint():
            self.wp_listbox.delete(tk.END)
            self._update_wp_display()
    
    def _clear_wps(self):
        if messagebox.askyesno("Confirm", "Clear all?"):
            self.waypoint_placer.clear_waypoints()
            self.wp_listbox.delete(0, tk.END)
            self._update_wp_display()
    
    def _save_wps(self):
        if self.waypoint_placer.save_waypoints(str(self.working_dir / "waypoints.pkl")):
            self._log(f"Saved {len(self.waypoint_placer.waypoints)} waypoints")
    
    def _plan_mission(self):
        try:
            wps = self.waypoint_placer.waypoints
            if len(wps) < 2:
                messagebox.showerror("Error", "Need 2+ waypoints")
                return
            
            if PipelineStage.IMAGE_CLEANUP in self.state.completed_stages:
                map_path = self.state.data['image_cleanup']['output_path']
            elif PipelineStage.DXF_CONVERSION in self.state.completed_stages:
                map_path = self.state.data['dxf_conversion']['output_path']
            else:
                messagebox.showerror("Error", "No map")
                return
            
            locs = []
            for wp in wps:
                pos = Position(X=float(wp['x']), Y=float(wp['y']), Z=0.0)
                pose = Pose(Position=pos, Theta=wp.get('orientation', 0.0))
                locs.append(Location(ID=wp['id'], Name=wp['name'], Pose=pose, waypoint_type=wp['type']))
            
            if not self.path_planner.load_map_and_waypoints(map_path, locs):
                messagebox.showerror("Error", "Failed to load map")
                return
            
            if self.mission_var.get() == 'optimized':
                locs = self.path_planner.optimize_waypoint_order(locs)
            
            self.path_segments = []
            self.current_path = []
            
            for i in range(len(locs) - 1):
                path = self.path_planner.plan_single_path(locs[i], locs[i+1])
                if path:
                    self.path_segments.append((locs[i].ID, locs[i+1].ID, path))
                    self.current_path.extend(path)
                    segs = self.path_planner.detect_edge_types(path)
                    self.path_planner.edge_segments[(locs[i].ID, locs[i+1].ID)] = segs
            
            if self.current_path:
                self.simulator.set_path(self.current_path)
                self._update_path_display()
                self._log(f"Planned: {len(self.path_segments)} segments, {len(self.current_path)} points")
                self.state.set_stage_complete(PipelineStage.PATH_PLANNING, {})
                self.stage_vars[PipelineStage.PATH_PLANNING].set(True)
        except Exception as e:
            logger.error(f"Planning failed: {e}")
            self._log(f"Error: {e}")
    
    def _update_preview(self, path):
        try:
            img = cv2.imread(path)
            if img is not None:
                self.ax.clear()
                self.ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                self.ax.set_aspect('equal')
                self.canvas.draw()
        except Exception as e:
            logger.error(f"Preview failed: {e}")
    
    def _update_wp_display(self):
        if not self.waypoint_placer.waypoints:
            return
        if PipelineStage.IMAGE_CLEANUP in self.state.completed_stages:
            map_path = self.state.data['image_cleanup']['output_path']
        elif PipelineStage.DXF_CONVERSION in self.state.completed_stages:
            map_path = self.state.data['dxf_conversion']['output_path']
        else:
            return
        try:
            img = cv2.imread(map_path)
            if img is None:
                return
            self.ax.clear()
            self.ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            for wp in self.waypoint_placer.waypoints:
                color = InteractiveWaypointPlacer.COLORS.get(wp['type'], '#FFF')
                self.ax.add_patch(Circle((wp['x'], wp['y']), self.config.waypoint_size, color=color, alpha=0.8))
                self.ax.annotate(wp['id'], (wp['x'], wp['y']), textcoords="offset points", xytext=(0, -25), ha='center', fontsize=8, fontweight='bold')
            self.ax.set_aspect('equal')
            self.canvas.draw()
        except Exception as e:
            logger.error(f"Display failed: {e}")
    
    def _update_path_display(self):
        self._update_wp_display()
        if self.current_path:
            self.ax.plot([p[0] for p in self.current_path], [p[1] for p in self.current_path], 'b-', lw=2, alpha=0.7)
        self.canvas.draw()
    
    def _run_sim(self):
        if not self.current_path:
            messagebox.showerror("Error", "No path")
            return
        self.simulation_running = True
        self.simulator.start()
        self._animate()
    
    def _pause_sim(self):
        self.simulation_running = False
        self.simulator.stop()
    
    def _stop_sim(self):
        self.simulation_running = False
        self.simulator.stop()
        if self.animation_id:
            self.root.after_cancel(self.animation_id)
    
    def _reset_sim(self):
        self._stop_sim()
        self.simulator.reset()
        self._update_path_display()
    
    def _animate(self):
        if not self.simulation_running:
            return
        
        # Update progress bar
        if self.current_path and len(self.current_path) > 1:
            progress = (self.simulator.path_index / (len(self.current_path) - 1)) * 100
            self.progress_var.set(progress)
        
        # Apply speed multiplier
        dt = (1.0 / self.config.simulation_fps) * self.simulation_speed
        
        if self.simulator.update(dt):
            self._draw_robot()
            self.animation_id = self.root.after(int(1000 / self.config.simulation_fps), self._animate)
        else:
            if self.loop_simulation and self.current_path:
                # Loop mode: reset and continue
                self.simulator.reset()
                self.simulator.start()
                self._animate()
            else:
                self.simulation_running = False
                self.progress_var.set(100)
                self._log("Simulation complete")
    
    def _draw_robot(self):
        if self.simulator.position is None:
            return
        self._update_path_display()
        x, y = self.simulator.position
        colors = self.theme_manager.get_colors()
        self.ax.add_patch(Circle((x, y), self.config.robot_radius, color=colors['robot_color'], alpha=0.8))
        dx = math.cos(self.simulator.orientation) * self.config.robot_radius * 1.5
        dy = math.sin(self.simulator.orientation) * self.config.robot_radius * 1.5
        self.ax.arrow(x, y, dx, dy, head_width=8, head_length=5, fc='darkred', ec='darkred')
        self.canvas.draw()
    
    def _import_json(self):
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if path:
            try:
                with open(path) as f:
                    data = json.load(f)
                if 'Locations' in data:
                    self.waypoint_placer.waypoints = []
                    self.wp_listbox.delete(0, tk.END)
                    for loc in data['Locations']:
                        wp = {'id': loc['ID'], 'name': loc['Name'], 'type': loc.get('Type', 'station'),
                              'x': loc['Pose']['Position']['X'], 'y': loc['Pose']['Position']['Y'],
                              'orientation': loc['Pose'].get('Theta', 0.0), 'dwell_time': loc.get('DwellTime', 2.0)}
                        self.waypoint_placer.waypoints.append(wp)
                        self.wp_listbox.insert(tk.END, f"{wp['id']}: {wp['name']}")
                    self._update_wp_display()
                    self._update_wp_count()
                    self._log(f"Imported {len(data['Locations'])} waypoints")
            except Exception as e:
                messagebox.showerror("Error", f"Import failed: {e}")
    
    def _export_json(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
        if path:
            self.waypoint_manager.waypoints = []
            for wp in self.waypoint_placer.waypoints:
                pos = Position(X=float(wp['x']), Y=float(wp['y']), Z=0.0)
                pose = Pose(Position=pos, Theta=wp.get('orientation', 0.0))
                self.waypoint_manager.waypoints.append(Location(ID=wp['id'], Name=wp['name'], Pose=pose, waypoint_type=wp['type']))
            self.waypoint_manager.set_path_segments(self.path_segments)
            self.waypoint_manager.set_edge_segments(getattr(self.path_planner, 'edge_segments', {}))
            result = self.waypoint_manager.export_waypoints_json(path)
            if result['success']:
                self._log(f"Exported to {path}")
            else:
                messagebox.showerror("Error", f"Export failed: {result.get('error')}")
    
    def _apply_settings(self):
        self.config.grid_size = self.grid_size_var.get()
        self.config.turn_radius = self.turn_radius_var.get()
        self.config.path_smoothing = self.smoothing_var.get()
        self.config.pixels_per_meter = self.ppm_var.get()
        self.config.coordinate_system = self.coord_var.get()
        self._log("Settings applied")
    
    def _debug_map(self):
        if not hasattr(self.path_planner, 'original_map') or self.path_planner.original_map is None:
            messagebox.showerror("Error", "No map in planner")
            return
        try:
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes[0,0].imshow(self.path_planner.original_map, cmap='gray'); axes[0,0].set_title("Original"); axes[0,0].axis('off')
            axes[0,1].imshow(self.path_planner.binary_map, cmap='gray'); axes[0,1].set_title("Binary"); axes[0,1].axis('off')
            axes[0,2].imshow(self.path_planner.danger_zone, cmap='gray'); axes[0,2].set_title("Danger Zone"); axes[0,2].axis('off')
            axes[1,0].imshow(self.path_planner.occupancy_grid.astype(np.uint8)*255, cmap='gray'); axes[1,0].set_title("Occupancy"); axes[1,0].axis('off')
            p = np.ma.masked_where(self.path_planner.penalty_grid == float('inf'), self.path_planner.penalty_grid)
            im = axes[1,1].imshow(p, cmap='RdYlGn_r', vmin=0, vmax=20); axes[1,1].set_title("Penalty"); axes[1,1].axis('off')
            plt.colorbar(im, ax=axes[1,1], fraction=0.046)
            axes[1,2].imshow(self.path_planner.distance_map, cmap='hot'); axes[1,2].set_title("Distance"); axes[1,2].axis('off')
            plt.tight_layout()
            plt.savefig(str(self.working_dir / 'debug.png'), dpi=150)
            plt.show()
            self._log("Debug saved")
        except Exception as e:
            messagebox.showerror("Error", f"Debug failed: {e}")
    
    def _show_about(self):
        about_text = """AMR Preprocessing Pipeline v5.0

Features:
• Dark/Light theme support
• DXF/Image conversion
• Interactive waypoint placement
• A* path planning with penalties
• Manhattan + Bezier smoothing
• Edge types: Straight/Bezier/Pivot
• Metric/pixel export
• Robot simulation with speed control
• Project save/load
• Undo/Redo support
• Keyboard shortcuts

Keyboard Shortcuts:
Ctrl+S: Save Project
Ctrl+O: Open Project
Ctrl+Z: Undo
Ctrl+Y: Redo
Space: Play/Pause Simulation
Delete: Remove Waypoint

© 2024 AMR Systems"""
        messagebox.showinfo("About", about_text)
    
    # =========================================================================
    # PROJECT MANAGEMENT
    # =========================================================================
    
    def _new_project(self):
        """Create a new project, clearing all current data."""
        if self.waypoint_placer.waypoints or self.current_path:
            if not messagebox.askyesno("New Project", "Discard current work and start new project?"):
                return
        
        self.waypoint_placer.clear_waypoints()
        self.wp_listbox.delete(0, tk.END)
        self.path_segments = []
        self.current_path = []
        self.project_file = None
        self.undo_manager.clear()
        self.state = PipelineState()
        self.ax.clear()
        self.canvas.draw()
        self._update_wp_count()
        self._log("New project created")
    
    def _save_project(self):
        """Save current project to file."""
        if self.project_file:
            self._do_save_project(self.project_file)
        else:
            self._save_project_as()
    
    def _save_project_as(self):
        """Save current project to a new file."""
        path = filedialog.asksaveasfilename(
            defaultextension=".amr",
            filetypes=[("AMR Project", "*.amr"), ("JSON", "*.json")]
        )
        if path:
            self._do_save_project(path)
    
    def _do_save_project(self, path: str):
        """Actually save project to the given path."""
        try:
            project_data = {
                'version': '5.0',
                'config': {
                    'grid_size': self.config.grid_size,
                    'turn_radius': self.config.turn_radius,
                    'path_smoothing': self.config.path_smoothing,
                    'pixels_per_meter': self.config.pixels_per_meter,
                    'coordinate_system': self.config.coordinate_system,
                    'robot_speed': self.config.robot_speed
                },
                'waypoints': self.waypoint_placer.waypoints,
                'path_segments': [(s[0], s[1], list(s[2]) if len(s) > 2 else []) for s in self.path_segments],
                'input_file': self.input_file,
                'stage_data': {k.value: v for k, v in self.state.data.items()} if self.state.data else {},
                'completed_stages': [s.value for s in self.state.completed_stages]
            }
            
            with open(path, 'w') as f:
                json.dump(project_data, f, indent=2)
            
            self.project_file = path
            self._add_recent_file(path)
            self._log(f"Project saved: {Path(path).name}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save project: {e}")
    
    def _load_project(self):
        """Load a project from file."""
        path = filedialog.askopenfilename(
            filetypes=[("AMR Project", "*.amr"), ("JSON", "*.json")]
        )
        if path:
            self._do_load_project(path)
    
    def _open_recent_project(self, path: str):
        """Open a project from the recent files list."""
        if Path(path).exists():
            self._do_load_project(path)
        else:
            messagebox.showerror("Error", f"File not found: {path}")
            self.recent_files.remove(path)
            self._save_recent_files()
            self._update_recent_menu()
    
    def _do_load_project(self, path: str):
        """Actually load project from the given path."""
        try:
            with open(path) as f:
                data = json.load(f)
            
            # Restore config
            if 'config' in data:
                cfg = data['config']
                self.config.grid_size = cfg.get('grid_size', self.config.grid_size)
                self.config.turn_radius = cfg.get('turn_radius', self.config.turn_radius)
                self.config.path_smoothing = cfg.get('path_smoothing', self.config.path_smoothing)
                self.config.pixels_per_meter = cfg.get('pixels_per_meter', self.config.pixels_per_meter)
                self.config.coordinate_system = cfg.get('coordinate_system', self.config.coordinate_system)
                
                # Update UI
                self.grid_size_var.set(self.config.grid_size)
                self.turn_radius_var.set(self.config.turn_radius)
                self.smoothing_var.set(self.config.path_smoothing)
                self.ppm_var.set(self.config.pixels_per_meter)
                self.coord_var.set(self.config.coordinate_system)
            
            # Restore waypoints
            if 'waypoints' in data:
                self.waypoint_placer.waypoints = data['waypoints']
                self.wp_listbox.delete(0, tk.END)
                for wp in self.waypoint_placer.waypoints:
                    self.wp_listbox.insert(tk.END, f"{wp['id']}: {wp['name']}")
            
            # Restore paths
            if 'path_segments' in data:
                self.path_segments = [(s[0], s[1], [tuple(p) for p in s[2]]) for s in data['path_segments']]
                self.current_path = []
                for seg in self.path_segments:
                    if len(seg) > 2:
                        self.current_path.extend(seg[2])
            
            # Restore input file
            if 'input_file' in data and data['input_file']:
                self.input_file = data['input_file']
                if Path(self.input_file).exists():
                    self.file_label.config(text=Path(self.input_file).name)
            
            self.project_file = path
            self._add_recent_file(path)
            self._update_wp_count()
            self._update_wp_display()
            self._log(f"Project loaded: {Path(path).name}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load project: {e}")
    
    # =========================================================================
    # UNDO/REDO
    # =========================================================================
    
    def _undo(self):
        """Undo the last action."""
        action = self.undo_manager.undo()
        if action:
            if action['type'] == 'add_waypoint':
                # Remove the waypoint that was added
                if self.waypoint_placer.waypoints:
                    wp = action['data']
                    self.waypoint_placer.waypoints = [w for w in self.waypoint_placer.waypoints if w['id'] != wp['id']]
                    self.wp_listbox.delete(0, tk.END)
                    for w in self.waypoint_placer.waypoints:
                        self.wp_listbox.insert(tk.END, f"{w['id']}: {w['name']}")
                    self._update_wp_display()
                    self._update_wp_count()
            elif action['type'] == 'remove_waypoint':
                # Re-add the waypoint that was removed
                wp = action['data']
                self.waypoint_placer.waypoints.append(wp)
                self.wp_listbox.insert(tk.END, f"{wp['id']}: {wp['name']}")
                self._update_wp_display()
                self._update_wp_count()
            self._log("Undo performed")
        else:
            self._log("Nothing to undo")
    
    def _redo(self):
        """Redo the last undone action."""
        action = self.undo_manager.redo()
        if action:
            if action['type'] == 'add_waypoint':
                wp = action['data']
                self.waypoint_placer.waypoints.append(wp)
                self.wp_listbox.insert(tk.END, f"{wp['id']}: {wp['name']}")
                self._update_wp_display()
                self._update_wp_count()
            elif action['type'] == 'remove_waypoint':
                wp = action['data']
                self.waypoint_placer.waypoints = [w for w in self.waypoint_placer.waypoints if w['id'] != wp['id']]
                self.wp_listbox.delete(0, tk.END)
                for w in self.waypoint_placer.waypoints:
                    self.wp_listbox.insert(tk.END, f"{w['id']}: {w['name']}")
                self._update_wp_display()
                self._update_wp_count()
            self._log("Redo performed")
        else:
            self._log("Nothing to redo")
    
    # =========================================================================
    # ZOOM CONTROLS
    # =========================================================================
    
    def _zoom_in(self):
        """Zoom in on the map."""
        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()
        x_center = (xlim[0] + xlim[1]) / 2
        y_center = (ylim[0] + ylim[1]) / 2
        x_range = (xlim[1] - xlim[0]) / 2 * 0.8
        y_range = (ylim[1] - ylim[0]) / 2 * 0.8
        self.ax.set_xlim(x_center - x_range, x_center + x_range)
        self.ax.set_ylim(y_center - y_range, y_center + y_range)
        self.canvas.draw()
    
    def _zoom_out(self):
        """Zoom out on the map."""
        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()
        x_center = (xlim[0] + xlim[1]) / 2
        y_center = (ylim[0] + ylim[1]) / 2
        x_range = (xlim[1] - xlim[0]) / 2 * 1.25
        y_range = (ylim[1] - ylim[0]) / 2 * 1.25
        self.ax.set_xlim(x_center - x_range, x_center + x_range)
        self.ax.set_ylim(y_center - y_range, y_center + y_range)
        self.canvas.draw()
    
    def _zoom_reset(self):
        """Reset zoom to fit the entire map."""
        self.ax.autoscale()
        self.canvas.draw()
    
    # =========================================================================
    # THEME
    # =========================================================================
    
    def _toggle_theme(self):
        """Toggle between light and dark theme."""
        self.theme_manager.toggle_theme()
        self._apply_theme()
        self._update_wp_display()
        self._log(f"Theme: {self.theme_manager.current_theme.value}")
    
    # =========================================================================
    # MAP EDITOR
    # =========================================================================
    
    def _set_map_edit_mode(self, mode):
        """Set map editing mode: 'draw', 'erase', or None."""
        self.map_edit_mode = mode
        if mode == 'draw':
            self.mode_var.set("Draw Obs")
            self._log("Map Edit: Draw obstacle mode")
        elif mode == 'erase':
            self.mode_var.set("Erase Obs")
            self._log("Map Edit: Erase obstacle mode")
        else:
            self.mode_var.set("Navigate")
            self._log("Map Edit: Disabled")
    
    # =========================================================================
    # WAYPOINT HELPERS
    # =========================================================================
    
    def _delete_selected_waypoint(self):
        """Delete the currently selected waypoint."""
        selection = self.wp_listbox.curselection()
        if selection:
            idx = selection[0]
            if idx < len(self.waypoint_placer.waypoints):
                wp = self.waypoint_placer.waypoints.pop(idx)
                self.undo_manager.push('remove_waypoint', wp)
                self.wp_listbox.delete(idx)
                self._update_wp_display()
                self._update_wp_count()
                self._log(f"Deleted waypoint: {wp['id']}")
    
    def _select_all_waypoints(self):
        """Select all waypoints in the listbox."""
        self.wp_listbox.select_set(0, tk.END)
    
    def _update_wp_count(self):
        """Update the waypoint count in the status bar."""
        count = len(self.waypoint_placer.waypoints)
        self.wp_count_var.set(f"WP: {count}")
    
    # =========================================================================
    # VIEW TOGGLES
    # =========================================================================
    
    def _toggle_grid(self):
        """Toggle grid overlay on the map."""
        if self.ax.xaxis.get_visible():
            self.ax.grid(True, alpha=0.3)
        else:
            self.ax.grid(False)
        self.canvas.draw()
    
    def _toggle_danger_zones(self):
        """Toggle danger zone visualization."""
        if hasattr(self.path_planner, 'danger_zone') and self.path_planner.danger_zone is not None:
            self.ax.imshow(self.path_planner.danger_zone, cmap='Reds', alpha=0.3)
            self.canvas.draw()
            self._log("Danger zones displayed")
        else:
            self._log("No danger zone data available")
    
    # =========================================================================
    # PATH STATISTICS
    # =========================================================================
    
    def _export_path_stats(self):
        """Export path statistics to a file."""
        if not self.current_path:
            messagebox.showinfo("Info", "No path to analyze")
            return
        
        # Calculate statistics
        total_distance = 0
        for i in range(len(self.current_path) - 1):
            p1, p2 = self.current_path[i], self.current_path[i + 1]
            total_distance += math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
        
        distance_meters = total_distance / self.config.pixels_per_meter
        estimated_time = distance_meters / (self.config.robot_speed / self.config.pixels_per_meter)
        
        stats = {
            'total_points': len(self.current_path),
            'total_segments': len(self.path_segments),
            'total_distance_pixels': round(total_distance, 2),
            'total_distance_meters': round(distance_meters, 2),
            'estimated_time_seconds': round(estimated_time, 2),
            'waypoints': len(self.waypoint_placer.waypoints)
        }
        
        # Save to file
        stats_path = self.working_dir / 'path_statistics.json'
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        # Show summary
        msg = f"""Path Statistics:
• Total Points: {stats['total_points']}
• Distance: {stats['total_distance_meters']:.2f} m
• Est. Time: {stats['estimated_time_seconds']:.1f} s
• Waypoints: {stats['waypoints']}

Saved to: {stats_path}"""
        messagebox.showinfo("Path Statistics", msg)
        self._log("Path stats exported")
    
    # =========================================================================
    # KEYBOARD HELPERS
    # =========================================================================
    
    def _toggle_simulation(self):
        """Toggle simulation play/pause."""
        if self.simulation_running:
            self._pause_sim()
        else:
            self._run_sim()
    
    def _cancel_operation(self):
        """Cancel current operation (Escape key)."""
        if self.map_edit_mode:
            self._set_map_edit_mode(None)
        elif self.simulation_running:
            self._stop_sim()
    
    def _show_shortcuts(self):
        """Show keyboard shortcuts dialog."""
        shortcuts = """Keyboard Shortcuts:

FILE
  Ctrl+N     New Project
  Ctrl+O     Open Project
  Ctrl+S     Save Project
  Ctrl+E     Export JSON

EDIT
  Ctrl+Z     Undo
  Ctrl+Y     Redo
  Delete     Delete Selected Waypoint

VIEW
  Ctrl++     Zoom In
  Ctrl+-     Zoom Out
  Ctrl+0     Reset Zoom
  F11        Toggle Theme

SIMULATION
  Space      Play/Pause
  Escape     Cancel/Stop"""
        messagebox.showinfo("Keyboard Shortcuts", shortcuts)
    
    def _log(self, msg):
        self.results_text.insert(tk.END, f"{msg}\n")
        self.results_text.see(tk.END)
        logger.info(msg)
    
    def run(self):
        self.root.mainloop()


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n" + "="*60)
    print("  AMR Preprocessing Pipeline v5.0")
    print("  Industrial Floor Line Feeding & Material Flow")
    print("="*60 + "\n")
    print("Features:")
    print("  ✅ Dark/Light theme support")
    print("  ✅ DXF/Image conversion")
    print("  ✅ Interactive waypoint placement")
    print("  ✅ A* path planning with penalties")
    print("  ✅ Manhattan + Bezier smoothing")
    print("  ✅ Edge types: Straight/Bezier/Pivot")
    print("  ✅ Metric/pixel coordinate export")
    print("  ✅ Robot simulation with speed control")
    print("  ✅ Project save/load (.amr format)")
    print("  ✅ Undo/Redo support")
    print("  ✅ Keyboard shortcuts\n")
    print("Shortcuts: Ctrl+S (Save), Ctrl+Z (Undo), Space (Play/Pause)\n")
    
    try:
        app = AMRPipelineGUI()
        app.run()
    except Exception as e:
        logger.error(f"Failed: {e}", exc_info=True)
        print(f"\nError: {e}")
        input("Press Enter to exit...")


if __name__ == "__main__":
    main()