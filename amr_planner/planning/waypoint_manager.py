# -*- coding: utf-8 -*-
"""
AMR Planner - Waypoint Manager
==============================
Manages waypoints and exports to JSON format.
"""

import json
import pickle
import logging
from typing import Dict, List, Tuple, Any, Optional

from ..config import PipelineConfig
from ..models import Location, Position, Pose

logger = logging.getLogger(__name__)


class WaypointManager:
    """Manages waypoints and path segments, handles exports."""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.waypoints: List[Location] = []
        self.path_segments: List[Tuple[str, str, List[Tuple[int, int]]]] = []
        self.edge_segments: Dict[Tuple[str, str], Any] = {}
        
    def load_waypoints_from_pickle(self, path: str) -> bool:
        """Load waypoints from a pickle file."""
        try:
            with open(path, 'rb') as f:
                data = pickle.load(f)
            
            self.waypoints = []
            for wp in data:
                pos = Position(X=float(wp['x']), Y=float(wp['y']), Z=0.0)
                pose = Pose(Position=pos, Theta=wp.get('orientation', 0.0))
                self.waypoints.append(Location(
                    ID=wp['id'],
                    Name=wp['name'],
                    Pose=pose,
                    waypoint_type=wp.get('type', 'station'),
                    dwell_time=wp.get('dwell_time', 0.0)
                ))
            
            logger.info(f"Loaded {len(self.waypoints)} waypoints from {path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load waypoints: {e}")
            return False
    
    def set_path_segments(self, segments: List[Tuple[str, str, List[Tuple[int, int]]]]) -> None:
        """Set the planned path segments."""
        self.path_segments = segments
        
    def set_edge_segments(self, segments: Dict[Tuple[str, str], Any]) -> None:
        """Set the edge type segments."""
        self.edge_segments = segments
    
    def export_waypoints_json(self, output_path: str) -> Dict[str, Any]:
        """
        Export waypoints and paths to JSON format.
        
        Args:
            output_path: Path for output JSON file
            
        Returns:
            Dict with 'success' bool and either 'output_path' or 'error'
        """
        try:
            use_meters = self.config.coordinate_system == "meters"
            if use_meters:
                scale = self.config.coordinate_scale_factor / self.config.pixels_per_meter
            else:
                scale = self.config.coordinate_scale_factor
            
            # Build locations list
            locations = []
            for wp in self.waypoints:
                locations.append({
                    "__typename": "Edge",
                    "ID": wp.ID,
                    "Name": wp.Name,
                    "Type": wp.waypoint_type,
                    "DwellTime": wp.dwell_time,
                    "Pose": {
                        "Position": {
                            "X": wp.Pose.Position.X * scale,
                            "Y": wp.Pose.Position.Y * scale,
                            "Z": 0.0
                        },
                        "Theta": wp.Pose.Theta
                    }
                })
            
            # Build edges list
            edges = []
            for i, seg in enumerate(self.path_segments):
                if len(seg) >= 3:
                    start_id, end_id, path = seg[:3]
                    path_points = [
                        {"X": p[0] * scale, "Y": p[1] * scale, "Z": 0.0}
                        for p in path
                    ]
                    
                    edge = {
                        "ID": f"Edge_{i + 1}",
                        "Name": f"{start_id} to {end_id}",
                        "wpBegin": start_id,
                        "wpEnd": end_id,
                        "PathData": {
                            "PathPoints": path_points,
                            "TotalPoints": len(path_points),
                            "DistanceUnit": "meters" if use_meters else "pixels"
                        }
                    }
                    
                    # Add edge segments if available
                    if (start_id, end_id) in self.edge_segments:
                        edge["EdgeSegments"] = [
                            s.to_dict() for s in self.edge_segments[(start_id, end_id)]
                        ]
                    
                    edges.append(edge)
            
            # Build output structure
            output = {
                "MapMetadata": {
                    "PixelsPerMeter": self.config.pixels_per_meter,
                    "CoordinateSystem": self.config.coordinate_system,
                    "GridSize": self.config.grid_size,
                    "Version": "5.0",
                    "Algorithm": "Theta*"
                },
                "Locations": locations,
                "Edges": edges,
                "NavigationSettings": {
                    "ManhattanStyle": False,  # Theta* uses any-angle
                    "PathSmoothing": self.config.path_smoothing,
                    "TurnRadius": self.config.turn_radius,
                    "RobotSpeed": self.config.robot_speed,
                    "SafetyMargin": self.config.safety_margin
                }
            }
            
            with open(output_path, 'w') as f:
                json.dump(output, f, indent=2)
            
            logger.info(f"Exported {len(locations)} waypoints and {len(edges)} edges to {output_path}")
            return {'success': True, 'output_path': output_path}
            
        except Exception as e:
            logger.error(f"JSON export failed: {e}")
            return {'success': False, 'error': str(e)}
