# -*- coding: utf-8 -*-
"""
AMR Planner - Enumerations
==========================
All enums used across the AMR planner system.
"""

from enum import Enum


class PipelineStage(Enum):
    """Pipeline processing stages."""
    DXF_CONVERSION = "dxf_conversion"
    VMAP_CONVERSION = "vmap_conversion"
    IMAGE_CLEANUP = "image_cleanup"
    WAYPOINT_PLACEMENT = "waypoint_placement"
    WAYPOINT_EXPORT = "waypoint_export"
    PATH_PLANNING = "path_planning"
    PATH_SIMULATION = "path_simulation"
    ROBOT_EXPORT = "robot_export"


class MissionMode(Enum):
    """Mission planning modes."""
    SINGLE = "single"
    VISIT_ALL = "visit_all"
    OPTIMIZED = "optimized"


class EdgeType(Enum):
    """Path edge segment types."""
    STRAIGHT_LINE = "straight_line"
    BEZIER_CURVE = "bezier_curve"
    PIVOT = "pivot"


class RobotState(Enum):
    """Robot simulation states."""
    IDLE = "idle"
    MOVING = "moving"
    PAUSED = "paused"
    COMPLETED = "completed"
    PIVOTING = "pivoting"
