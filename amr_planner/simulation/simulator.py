# -*- coding: utf-8 -*-
"""
AMR Planner - Robot Simulator
=============================
Simulates robot movement along planned paths.
"""

import math
import logging
from typing import List, Tuple, Optional

from ..config import PipelineConfig
from ..enums import RobotState

logger = logging.getLogger(__name__)


class AMRSimulator:
    """Simulates AMR movement along a planned path."""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.position: Optional[List[float]] = None
        self.orientation: float = 0.0
        self.path: List[Tuple[int, int]] = []
        self.path_index: int = 0
        self.state: RobotState = RobotState.IDLE
        self.velocity: float = 0.0
        self.target_velocity: float = config.robot_speed
        
    def set_path(self, path: List[Tuple[int, int]]) -> None:
        """Set the path for simulation."""
        self.path = path
        self.path_index = 0
        if path:
            self.position = [float(path[0][0]), float(path[0][1])]
            self.state = RobotState.IDLE
            self.velocity = 0.0
        logger.info(f"Simulator path set: {len(path)} points")
    
    def start(self) -> None:
        """Start simulation."""
        if self.path:
            self.state = RobotState.MOVING
            logger.info("Simulation started")
            
    def stop(self) -> None:
        """Pause simulation."""
        self.state = RobotState.PAUSED
        logger.info("Simulation paused")
        
    def reset(self) -> None:
        """Reset simulation to start."""
        self.path_index = 0
        if self.path:
            self.position = [float(self.path[0][0]), float(self.path[0][1])]
        self.state = RobotState.IDLE
        self.velocity = 0.0
        self.orientation = 0.0
        logger.info("Simulation reset")
    
    def update(self, dt: float) -> bool:
        """
        Update simulation state.
        
        Args:
            dt: Time delta in seconds
            
        Returns:
            True if still moving, False if completed or stopped
        """
        if self.state != RobotState.MOVING:
            return False
            
        if not self.path or self.path_index >= len(self.path) - 1:
            self.state = RobotState.COMPLETED
            logger.info("Simulation completed")
            return False
        
        # Smooth velocity ramping
        accel = self.config.robot_speed * 2.0  # Acceleration rate
        if self.velocity < self.target_velocity:
            self.velocity = min(self.velocity + accel * dt, self.target_velocity)
        
        target = self.path[self.path_index + 1]
        dx = target[0] - self.position[0]
        dy = target[1] - self.position[1]
        distance = math.sqrt(dx * dx + dy * dy)
        
        # Update orientation smoothly
        if distance > 0:
            target_orientation = math.atan2(dy, dx)
            # Smooth orientation interpolation
            angle_diff = target_orientation - self.orientation
            while angle_diff > math.pi:
                angle_diff -= 2 * math.pi
            while angle_diff < -math.pi:
                angle_diff += 2 * math.pi
            self.orientation += angle_diff * min(1.0, dt * 5.0)
        
        step = self.velocity * dt
        
        if step >= distance:
            # Reached waypoint
            self.position = [float(target[0]), float(target[1])]
            self.path_index += 1
        else:
            # Move towards target
            ratio = step / distance
            self.position[0] += dx * ratio
            self.position[1] += dy * ratio
        
        return True
    
    @property
    def progress(self) -> float:
        """Get simulation progress as percentage (0-100)."""
        if not self.path:
            return 0.0
        return (self.path_index / max(1, len(self.path) - 1)) * 100.0
