# -*- coding: utf-8 -*-
"""
AMR Planner - Data Models
=========================
Data classes for positions, poses, locations, and edge segments.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any

from .enums import EdgeType


@dataclass
class Position:
    """3D position coordinates."""
    X: float
    Y: float
    Z: float = 0.0
    
    def to_dict(self) -> Dict[str, float]:
        return {"X": self.X, "Y": self.Y, "Z": self.Z}
    
    def to_tuple(self) -> Tuple[float, float]:
        return (self.X, self.Y)


@dataclass
class Pose:
    """Robot pose with position and orientation."""
    Position: Optional[Position] = None
    Theta: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "__typename": "Pose",
            "Position": self.Position.to_dict() if self.Position else None,
            "Theta": self.Theta
        }


@dataclass
class Location:
    """Named location/waypoint on the map."""
    ID: str = ""
    Name: str = ""
    Priority: Optional[int] = None
    ObscuredBy: Optional[str] = None
    Pose: Optional[Pose] = None
    waypoint_type: str = "station"
    dwell_time: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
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
    """Path segment with edge type and control data."""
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
