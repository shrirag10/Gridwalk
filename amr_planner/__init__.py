# -*- coding: utf-8 -*-
"""
AMR Planner Package
===================
Autonomous Mobile Robot mission planning with Theta* algorithm.
"""

from .enums import PipelineStage, MissionMode, EdgeType, RobotState
from .models import Position, Pose, Location, EdgeSegment
from .config import PipelineConfig, PipelineState
from .utils import setup_logging, ensure_directory

from .converters import DXFConverter, ImageCleaner
from .planning import ThetaStarPlanner, WaypointManager
from .simulation import AMRSimulator
from .ui import InteractiveWaypointPlacer, AMRPipelineGUI

__version__ = "5.0.0"
__all__ = [
    # Enums
    'PipelineStage', 'MissionMode', 'EdgeType', 'RobotState',
    # Models
    'Position', 'Pose', 'Location', 'EdgeSegment',
    # Config
    'PipelineConfig', 'PipelineState',
    # Utils
    'setup_logging', 'ensure_directory',
    # Components
    'DXFConverter', 'ImageCleaner',
    'ThetaStarPlanner', 'WaypointManager',
    'AMRSimulator',
    'InteractiveWaypointPlacer', 'AMRPipelineGUI',
]
