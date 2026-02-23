# -*- coding: utf-8 -*-
"""
AMR Planner - Theta* Path Planner
=================================
Any-angle path planning using Theta* algorithm with penalty-based cost.

Theta* provides smoother paths than A* by allowing any-angle movement
through line-of-sight checks between nodes.
"""

import math
import heapq
import logging
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import cv2

from ..config import PipelineConfig
from ..models import Location, EdgeSegment
from ..enums import EdgeType

logger = logging.getLogger(__name__)


class ThetaStarPlanner:
    """
    Theta* path planner with penalty-based cost system.
    
    Provides any-angle path planning for smoother, more realistic robot paths
    compared to grid-constrained A*.
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.map_loaded = False
        self.waypoints: List[Location] = []
        self.edge_segments: Dict[Tuple[str, str], List[EdgeSegment]] = {}
        
        # Map data (initialized in load_map_and_waypoints)
        self.original_map: Optional[np.ndarray] = None
        self.binary_map: Optional[np.ndarray] = None
        self.height: int = 0
        self.width: int = 0
        self.grid_width: int = 0
        self.grid_height: int = 0
        self.occupancy_grid: Optional[np.ndarray] = None
        self.penalty_grid: Optional[np.ndarray] = None
        self.distance_map: Optional[np.ndarray] = None
        self.danger_zone: Optional[np.ndarray] = None
        self.caution_zone: Optional[np.ndarray] = None
        self.safe_zone: Optional[np.ndarray] = None
        
    def load_map_and_waypoints(self, map_path: str, waypoints: List[Location]) -> bool:
        """Load map image and waypoints for path planning."""
        try:
            self.original_map = cv2.imread(map_path, cv2.IMREAD_GRAYSCALE)
            if self.original_map is None:
                raise ValueError(f"Could not load: {map_path}")
            
            self.height, self.width = self.original_map.shape
            self.waypoints = waypoints
            
            # Gaussian blur to suppress JPEG artifacts while preserving wall detail
            blurred = cv2.GaussianBlur(self.original_map, (5, 5), 0.8)
            
            # Otsu's auto-threshold for optimal binary split
            _, self.binary_map = cv2.threshold(
                blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            
            # Auto-detect background polarity: ensure white=free, black=obstacle
            white_pixels = np.sum(self.binary_map > 127)
            black_pixels = np.sum(self.binary_map <= 127)
            if black_pixels > white_pixels:
                self.binary_map = cv2.bitwise_not(self.binary_map)
            
            # Light morphological cleaning: remove small noise without eroding walls
            clean_kernel = np.ones((3, 3), np.uint8)
            self.binary_map = cv2.morphologyEx(self.binary_map, cv2.MORPH_OPEN, clean_kernel)
            
            # === EXTERIOR MASKING FOR LIDAR/FACTORY MAPS ===
            # The exterior (outside factory walls) is also white in lidar maps.
            # Dilate walls to close small scan gaps, flood fill from corners to
            # find exterior, then mark it as non-navigable.
            self.binary_map = self._mask_exterior(self.binary_map)
            
            self._create_safety_zones()
            
            self.grid_width = self.width // self.config.grid_size
            self.grid_height = self.height // self.config.grid_size
            self.occupancy_grid = self._create_occupancy_grid()
            self.distance_map = cv2.distanceTransform(
                self.binary_map.astype(np.uint8), cv2.DIST_L2, 5
            )
            self.penalty_grid = self._create_penalty_grid()
            
            self.map_loaded = True
            logger.info(f"Map loaded: {self.width}x{self.height}, Grid: {self.grid_width}x{self.grid_height}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load map: {e}")
            return False
    
    def _create_safety_zones(self) -> None:
        """Create danger, caution, and safe zones around obstacles."""
        obstacles = cv2.bitwise_not(self.binary_map)
        
        k_danger = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, 
            (self.config.danger_zone_kernel, self.config.danger_zone_kernel)
        )
        k_caution = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, 
            (self.config.caution_zone_kernel, self.config.caution_zone_kernel)
        )
        k_safe = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, 
            (self.config.safe_zone_kernel, self.config.safe_zone_kernel)
        )
        
        self.danger_zone = cv2.bitwise_not(cv2.dilate(obstacles, k_danger))
        self.caution_zone = cv2.bitwise_not(cv2.dilate(obstacles, k_caution))
        self.safe_zone = cv2.bitwise_not(cv2.dilate(obstacles, k_safe))
    
    def _mask_exterior(self, binary_map: np.ndarray) -> np.ndarray:
        """
        Mask the exterior region of a lidar/factory map.
        
        Strategy: Heavily dilate wall pixels to create a solid factory footprint,
        then flood fill from borders to find exterior, and restrict navigable
        space to only the factory interior.
        """
        h, w = binary_map.shape
        
        # Step 1: Extract wall pixels and dilate heavily to create factory footprint
        # The large kernel merges nearby walls into a solid factory shape
        obstacles = cv2.bitwise_not(binary_map)
        fill_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
        factory_fill = cv2.dilate(obstacles, fill_kernel)
        
        # Step 2: Flood fill from borders on the gap-closed map to find exterior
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
        
        # Step 3: Interior zone = everything NOT exterior
        # Includes the factory fill area (walls + nearby space)
        interior_zone = cv2.bitwise_not(exterior_mask)
        
        # Step 4: Navigable = original free space AND inside factory
        result = cv2.bitwise_and(binary_map, interior_zone)
        
        interior_pct = np.sum(result > 0) / result.size * 100
        logger.info(f"Exterior masked: {interior_pct:.1f}% interior free space")
        
        return result
    
    def _create_occupancy_grid(self) -> np.ndarray:
        """Create grid marking which cells are navigable."""
        grid = np.zeros((self.grid_height, self.grid_width), dtype=bool)
        gs = self.config.grid_size
        
        for gy in range(self.grid_height):
            for gx in range(self.grid_width):
                y_start, y_end = gy * gs, min((gy + 1) * gs, self.height)
                x_start, x_end = gx * gs, min((gx + 1) * gs, self.width)
                region = self.binary_map[y_start:y_end, x_start:x_end]
                # Cell is navigable if >70% is free space
                grid[gy, gx] = (np.sum(region > 127) / region.size) > 0.7
                
        return grid
    
    def _create_penalty_grid(self) -> np.ndarray:
        """Create grid with movement penalties based on proximity to obstacles."""
        penalty_grid = np.ones((self.grid_height, self.grid_width), dtype=float)
        gs = self.config.grid_size
        
        for gy in range(self.grid_height):
            for gx in range(self.grid_width):
                if not self.occupancy_grid[gy, gx]:
                    penalty_grid[gy, gx] = float('inf')
                else:
                    y_start, y_end = gy * gs, min((gy + 1) * gs, self.height)
                    x_start, x_end = gx * gs, min((gx + 1) * gs, self.width)
                    
                    penalty = 1.0
                    danger_region = self.danger_zone[y_start:y_end, x_start:x_end]
                    caution_region = self.caution_zone[y_start:y_end, x_start:x_end]
                    
                    # Add penalties for proximity to obstacles
                    if np.sum(danger_region == 0) / danger_region.size > 0.3:
                        penalty += self.config.wall_proximity_penalty
                    elif np.sum(caution_region == 0) / caution_region.size > 0.3:
                        penalty += self.config.caution_zone_penalty
                    
                    # Corridor reward for medium-distance paths
                    dist_region = self.distance_map[y_start:y_end, x_start:x_end]
                    if dist_region.size > 0:
                        avg_dist = np.mean(dist_region)
                        if 20 < avg_dist < 60:
                            penalty *= self.config.corridor_reward
                        elif avg_dist > 100:
                            penalty *= 1.5  # Slight penalty for very open areas
                    
                    penalty_grid[gy, gx] = max(penalty, 0.1)
                    
        return penalty_grid
    
    def pixel_to_grid(self, point: Tuple[float, float]) -> Tuple[int, int]:
        """Convert pixel coordinates to grid coordinates."""
        gx = max(0, min(int(point[0] // self.config.grid_size), self.grid_width - 1))
        gy = max(0, min(int(point[1] // self.config.grid_size), self.grid_height - 1))
        return (gx, gy)
    
    def grid_to_pixel(self, grid_point: Tuple[int, int]) -> Tuple[int, int]:
        """Convert grid coordinates to pixel coordinates (center of cell)."""
        gs = self.config.grid_size
        return (grid_point[0] * gs + gs // 2, grid_point[1] * gs + gs // 2)
    
    def is_valid_grid_cell(self, gx: int, gy: int) -> bool:
        """Check if grid cell is valid and navigable."""
        return (0 <= gx < self.grid_width and 
                0 <= gy < self.grid_height and 
                self.occupancy_grid[gy, gx])
    
    def euclidean_distance(self, p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
        """Calculate Euclidean distance between two grid points."""
        return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
    
    def line_of_sight(self, p1: Tuple[int, int], p2: Tuple[int, int]) -> bool:
        """
        Check if there's a clear line of sight between two grid cells.
        Uses Bresenham's line algorithm to check all cells along the line.
        
        This is the key Theta* enhancement over A*.
        """
        x0, y0 = p1
        x1, y1 = p2
        
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        
        # Handle edge cases
        if dx == 0 and dy == 0:
            return self.is_valid_grid_cell(x0, y0)
        
        err = dx - dy
        x, y = x0, y0
        
        while True:
            # Check if current cell is navigable
            if not self.is_valid_grid_cell(x, y):
                return False
            
            if x == x1 and y == y1:
                break
                
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy
        
        return True
    
    def theta_star(
        self, 
        start_grid: Tuple[int, int], 
        end_grid: Tuple[int, int]
    ) -> Optional[List[Tuple[int, int]]]:
        """
        Theta* pathfinding algorithm with any-angle path optimization.
        
        Unlike A*, Theta* allows paths at any angle by checking line-of-sight
        between nodes and their grandparents, producing smoother paths.
        
        Args:
            start_grid: Starting grid cell (gx, gy)
            end_grid: Goal grid cell (gx, gy)
            
        Returns:
            List of grid cells forming the path, or None if no path found
        """
        if not self.is_valid_grid_cell(start_grid[0], start_grid[1]):
            logger.warning(f"Start position {start_grid} is not navigable")
            return None
        if not self.is_valid_grid_cell(end_grid[0], end_grid[1]):
            logger.warning(f"End position {end_grid} is not navigable")
            return None
        
        # Priority queue: (f_score, counter, grid_cell)
        counter = 0
        open_set = [(0.0, counter, start_grid)]
        heapq.heapify(open_set)
        
        # Closed set - nodes already fully expanded
        closed_set = set()
        
        # Parent tracking - key Theta* feature
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {start_grid: start_grid}
        
        # Cost from start to each node
        g_score: Dict[Tuple[int, int], float] = {start_grid: 0.0}
        
        # 8-directional movement for better any-angle paths
        directions = [
            (1, 0), (0, 1), (-1, 0), (0, -1),  # Cardinal
            (1, 1), (1, -1), (-1, 1), (-1, -1)  # Diagonal
        ]
        
        iterations = 0
        max_iterations = self.grid_width * self.grid_height * 4
        
        while open_set and iterations < max_iterations:
            iterations += 1
            current = heapq.heappop(open_set)[2]
            
            # Skip if already processed
            if current in closed_set:
                continue
            closed_set.add(current)
            
            # Goal reached - reconstruct path
            if current == end_grid:
                path = []
                node = current
                while node != start_grid:
                    path.append(node)
                    node = came_from[node]
                path.append(start_grid)
                path.reverse()
                logger.info(f"Theta* path found: {len(path)} nodes, {iterations} iterations")
                return path
            
            parent = came_from[current]
            
            for dx, dy in directions:
                neighbor = (current[0] + dx, current[1] + dy)
                
                # Boundary check
                if not (0 <= neighbor[0] < self.grid_width and 
                        0 <= neighbor[1] < self.grid_height):
                    continue
                
                # Skip already expanded nodes
                if neighbor in closed_set:
                    continue
                
                # Obstacle check
                if not self.occupancy_grid[neighbor[1], neighbor[0]]:
                    continue
                
                # Get movement cost including penalties
                cell_cost = self.penalty_grid[neighbor[1], neighbor[0]]
                if cell_cost == float('inf'):
                    continue
                
                # === THETA* KEY DIFFERENCE ===
                # Check line-of-sight to grandparent (parent's parent via current's parent)
                if parent != current and self.line_of_sight(parent, neighbor):
                    # Direct path from parent to neighbor (skip current)
                    new_g = g_score[parent] + self.euclidean_distance(parent, neighbor) * cell_cost
                    update_from = parent
                else:
                    # Standard A* update from current
                    move_cost = math.sqrt(dx * dx + dy * dy)  # 1.0 or ~1.414 for diagonal
                    new_g = g_score[current] + move_cost * cell_cost
                    update_from = current
                
                # Update if this path is better
                if neighbor not in g_score or new_g < g_score[neighbor]:
                    came_from[neighbor] = update_from
                    g_score[neighbor] = new_g
                    # Use Euclidean heuristic (admissible for any-angle paths)
                    h = self.euclidean_distance(neighbor, end_grid)
                    f = new_g + h * 1.1  # Slight weight for faster search
                    counter += 1
                    heapq.heappush(open_set, (f, counter, neighbor))
        
        logger.warning(f"No path found after {iterations} iterations")
        return None
    
    def generate_bezier_curve(
        self, 
        p0: Tuple[float, float], 
        p1: Tuple[float, float], 
        p2: Tuple[float, float], 
        num_points: int = 10
    ) -> List[Tuple[int, int]]:
        """Generate points along a quadratic Bezier curve."""
        t = np.linspace(0, 1, num_points)
        points = []
        for ti in t:
            x = int((1 - ti) ** 2 * p0[0] + 2 * (1 - ti) * ti * p1[0] + ti ** 2 * p2[0])
            y = int((1 - ti) ** 2 * p0[1] + 2 * (1 - ti) * ti * p1[1] + ti ** 2 * p2[1])
            points.append((x, y))
        return points
    
    def smooth_path(
        self, 
        waypoints: List[Tuple[int, int]], 
        turn_radius: Optional[int] = None
    ) -> List[Tuple[int, int]]:
        """
        Smooth a path with Bezier curves at corners.
        
        Since Theta* already provides any-angle paths, this mainly
        adds smooth transitions at waypoints.
        """
        if turn_radius is None:
            turn_radius = self.config.turn_radius
        if len(waypoints) < 3:
            return waypoints
        
        smoothed = [waypoints[0]]
        
        for i in range(1, len(waypoints) - 1):
            prev, curr, next_pt = waypoints[i - 1], waypoints[i], waypoints[i + 1]
            
            # Direction vectors
            d_in = (curr[0] - prev[0], curr[1] - prev[1])
            d_out = (next_pt[0] - curr[0], next_pt[1] - curr[1])
            
            l_in = math.sqrt(d_in[0] ** 2 + d_in[1] ** 2)
            l_out = math.sqrt(d_out[0] ** 2 + d_out[1] ** 2)
            
            if l_in > 0 and l_out > 0:
                # Normalize directions
                d_in_n = (d_in[0] / l_in, d_in[1] / l_in)
                d_out_n = (d_out[0] / l_out, d_out[1] / l_out)
                
                # Calculate offset distances
                offset_in = min(turn_radius, l_in * 0.3)
                offset_out = min(turn_radius, l_out * 0.3)
                
                # Control points for Bezier curve
                p0 = (curr[0] - d_in_n[0] * offset_in, curr[1] - d_in_n[1] * offset_in)
                p2 = (curr[0] + d_out_n[0] * offset_out, curr[1] + d_out_n[1] * offset_out)
                
                # Add interpolated points from last smoothed point to p0
                if smoothed:
                    last = smoothed[-1]
                    dist = math.sqrt((p0[0] - last[0]) ** 2 + (p0[1] - last[1]) ** 2)
                    if dist > 5:
                        num_interp = max(2, int(dist / 20))
                        for t in range(1, num_interp):
                            ratio = t / num_interp
                            smoothed.append((
                                int(last[0] + (p0[0] - last[0]) * ratio),
                                int(last[1] + (p0[1] - last[1]) * ratio)
                            ))
                
                # Add Bezier curve points
                smoothed.extend(self.generate_bezier_curve(p0, curr, p2, 8))
            else:
                smoothed.append(curr)
        
        # Add final point with interpolation
        if smoothed:
            last = smoothed[-1]
            end = waypoints[-1]
            dist = math.sqrt((end[0] - last[0]) ** 2 + (end[1] - last[1]) ** 2)
            if dist > 5:
                num_interp = max(2, int(dist / 20))
                for t in range(1, num_interp):
                    ratio = t / num_interp
                    smoothed.append((
                        int(last[0] + (end[0] - last[0]) * ratio),
                        int(last[1] + (end[1] - last[1]) * ratio)
                    ))
        
        smoothed.append(waypoints[-1])
        return smoothed
    
    def plan_single_path(
        self, 
        start_wp: Location, 
        end_wp: Location
    ) -> Optional[List[Tuple[int, int]]]:
        """
        Plan a path between two waypoints using Theta*.
        
        Args:
            start_wp: Starting location
            end_wp: Ending location
            
        Returns:
            List of pixel coordinates forming the path, or None if no path found
        """
        if not self.map_loaded:
            logger.error("Map not loaded")
            return None
        
        start_pos = (start_wp.Pose.Position.X, start_wp.Pose.Position.Y)
        end_pos = (end_wp.Pose.Position.X, end_wp.Pose.Position.Y)
        
        start_grid = self.pixel_to_grid(start_pos)
        end_grid = self.pixel_to_grid(end_pos)
        
        # Run Theta* algorithm
        grid_path = self.theta_star(start_grid, end_grid)
        
        if grid_path is None:
            return None
        
        # Convert to pixel coordinates
        pixel_waypoints = [self.grid_to_pixel(gp) for gp in grid_path]
        
        # Apply smoothing if enabled
        if self.config.path_smoothing:
            return self.smooth_path(pixel_waypoints)
        
        return pixel_waypoints
    
    def optimize_waypoint_order(self, waypoints: List[Location]) -> List[Location]:
        """Optimize waypoint visit order using nearest-neighbor heuristic."""
        if len(waypoints) <= 2:
            return waypoints
        
        remaining = waypoints.copy()
        ordered = [remaining.pop(0)]
        
        while remaining:
            last_pos = (ordered[-1].Pose.Position.X, ordered[-1].Pose.Position.Y)
            min_dist = float('inf')
            nearest_idx = 0
            
            for i, wp in enumerate(remaining):
                dist = math.sqrt(
                    (wp.Pose.Position.X - last_pos[0]) ** 2 + 
                    (wp.Pose.Position.Y - last_pos[1]) ** 2
                )
                if dist < min_dist:
                    min_dist = dist
                    nearest_idx = i
            
            ordered.append(remaining.pop(nearest_idx))
        
        return ordered
    
    def detect_edge_types(self, path: List[Tuple[int, int]]) -> List[EdgeSegment]:
        """Classify path segments by edge type (straight, bezier, pivot)."""
        if len(path) < 2:
            return []
        
        segments = []
        current_orientation = 0.0
        
        for i in range(len(path) - 1):
            current = path[i]
            next_pt = path[i + 1]
            
            dx = next_pt[0] - current[0]
            dy = next_pt[1] - current[1]
            target_orientation = math.atan2(dy, dx)
            
            angle_diff = abs(math.degrees(target_orientation - current_orientation))
            angle_diff = min(angle_diff, 360 - angle_diff)
            
            if angle_diff > self.config.pivot_threshold:
                # Pivot in place, then move
                segments.append(EdgeSegment(
                    edge_type=EdgeType.PIVOT,
                    start_point=current,
                    end_point=current,
                    start_orientation=current_orientation,
                    end_orientation=target_orientation,
                    pivot_angle=math.radians(angle_diff)
                ))
                segments.append(EdgeSegment(
                    edge_type=EdgeType.STRAIGHT_LINE,
                    start_point=current,
                    end_point=next_pt,
                    start_orientation=target_orientation,
                    end_orientation=target_orientation,
                    allow_rotation_during_movement=False
                ))
            elif angle_diff > self.config.smooth_turn_threshold:
                # Bezier curve for smooth turn
                control_point = (current[0] + dx * 0.7, current[1] + dy * 0.7)
                segments.append(EdgeSegment(
                    edge_type=EdgeType.BEZIER_CURVE,
                    start_point=current,
                    end_point=next_pt,
                    start_orientation=current_orientation,
                    end_orientation=target_orientation,
                    control_points=[control_point]
                ))
            else:
                # Straight line
                segments.append(EdgeSegment(
                    edge_type=EdgeType.STRAIGHT_LINE,
                    start_point=current,
                    end_point=next_pt,
                    start_orientation=current_orientation,
                    end_orientation=target_orientation,
                    allow_rotation_during_movement=True
                ))
            
            current_orientation = target_orientation
        
        return segments
