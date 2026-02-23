# -*- coding: utf-8 -*-
"""
AMR Planner - Configuration
===========================
Pipeline configuration and state management.
"""

from dataclasses import dataclass, field
from typing import Dict, Set, Any
import logging

from .enums import PipelineStage


@dataclass
class PipelineConfig:
    """Configuration for all pipeline stages."""
    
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
    manhattan_style: bool = False  # Changed: Theta* uses any-angle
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


class PipelineState:
    """Tracks pipeline execution state."""
    
    def __init__(self):
        self.current_stage: PipelineStage = None
        self.completed_stages: Set[PipelineStage] = set()
        self.data: Dict[str, Any] = {}
        self.config = PipelineConfig()
        self._logger = logging.getLogger(__name__)
        
    def set_stage_complete(self, stage: PipelineStage, data: Any = None) -> None:
        """Mark a stage as complete with optional result data."""
        self.completed_stages.add(stage)
        if data is not None:
            self.data[stage.value] = data
        self._logger.info(f"Stage {stage.value} completed")
    
    def is_stage_complete(self, stage: PipelineStage) -> bool:
        """Check if a stage has been completed."""
        return stage in self.completed_stages
    
    def get_stage_data(self, stage: PipelineStage) -> Any:
        """Get data from a completed stage."""
        return self.data.get(stage.value)
    
    def reset(self) -> None:
        """Reset all pipeline state."""
        self.current_stage = None
        self.completed_stages.clear()
        self.data.clear()
