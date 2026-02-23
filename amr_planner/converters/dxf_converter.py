# -*- coding: utf-8 -*-
"""
AMR Planner - DXF Converter
===========================
Converts DXF files to PNG images for use in path planning.
"""

import logging
from typing import Dict, Any, Optional, Callable, List

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from ..config import PipelineConfig

logger = logging.getLogger(__name__)

# Optional ezdxf import
try:
    import ezdxf
    EZDXF_AVAILABLE = True
except ImportError:
    EZDXF_AVAILABLE = False
    logger.warning("ezdxf not available. DXF conversion disabled.")


class DXFConverter:
    """Converts DXF files to PNG images."""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        
    def detect_color_scheme(self, entities: List) -> str:
        """Detect whether DXF uses white-on-black or black-on-white scheme."""
        colors = []
        for entity in list(entities)[:50]:
            if hasattr(entity.dxf, 'color'):
                colors.append(entity.dxf.color)
        if not colors:
            return "black_on_white"
        return "white_on_black" if colors.count(7) > colors.count(0) else "black_on_white"
    
    def convert_dxf_to_png(
        self, 
        dxf_path: str, 
        output_path: str, 
        cancel_flag: Optional[Callable[[], bool]] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> Dict[str, Any]:
        """
        Convert a DXF file to PNG.
        
        Args:
            dxf_path: Path to input DXF file
            output_path: Path for output PNG file
            cancel_flag: Optional callable that returns True to cancel
            progress_callback: Optional callback(current, total) for progress
            
        Returns:
            Dict with 'success' bool and either 'output_path' or 'error'
        """
        if not EZDXF_AVAILABLE:
            return {'success': False, 'error': 'ezdxf not available'}
            
        try:
            logger.info(f"Converting DXF: {dxf_path}")
            doc = ezdxf.readfile(dxf_path)
            msp = doc.modelspace()
            entities = list(msp)
            
            if not entities:
                raise ValueError("No entities found in DXF file")
            
            total_entities = len(entities)
            color_scheme = self.detect_color_scheme(entities)
            bg_color = 'white' if color_scheme == "black_on_white" else 'black'
            line_color = 'black' if color_scheme == "black_on_white" else 'white'
            
            fig = Figure(figsize=(12, 12), dpi=self.config.dxf_dpi)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.axis('off')
            ax.set_facecolor(bg_color)
            
            bounds = {
                'min_x': float('inf'), 'min_y': float('inf'),
                'max_x': float('-inf'), 'max_y': float('-inf')
            }
            
            def update_bounds(x: float, y: float) -> None:
                bounds['min_x'] = min(bounds['min_x'], x)
                bounds['min_y'] = min(bounds['min_y'], y)
                bounds['max_x'] = max(bounds['max_x'], x)
                bounds['max_y'] = max(bounds['max_y'], y)
            
            entity_count = 0
            for i, entity in enumerate(entities):
                if cancel_flag and cancel_flag():
                    return {'success': False, 'error': 'Cancelled'}
                    
                if progress_callback and i % 100 == 0:
                    progress_callback(i, total_entities)
                    
                try:
                    if entity.dxftype() == 'LINE':
                        s, e = entity.dxf.start, entity.dxf.end
                        ax.plot([s[0], e[0]], [s[1], e[1]], 
                               color=line_color, linewidth=self.config.dxf_linewidth)
                        update_bounds(s[0], s[1])
                        update_bounds(e[0], e[1])
                        entity_count += 1
                        
                    elif entity.dxftype() == 'CIRCLE':
                        c, r = entity.dxf.center, entity.dxf.radius
                        ax.add_patch(plt.Circle((c[0], c[1]), r, fill=False, 
                                    color=line_color, linewidth=self.config.dxf_linewidth))
                        update_bounds(c[0]-r, c[1]-r)
                        update_bounds(c[0]+r, c[1]+r)
                        entity_count += 1
                        
                    elif entity.dxftype() == 'ARC':
                        c, r = entity.dxf.center, entity.dxf.radius
                        angles = np.linspace(
                            np.radians(entity.dxf.start_angle), 
                            np.radians(entity.dxf.end_angle), 50
                        )
                        x = c[0] + r * np.cos(angles)
                        y = c[1] + r * np.sin(angles)
                        ax.plot(x, y, color=line_color, linewidth=self.config.dxf_linewidth)
                        for xi, yi in zip(x, y):
                            update_bounds(xi, yi)
                        entity_count += 1
                        
                    elif entity.dxftype() == 'LWPOLYLINE':
                        points = list(entity.get_points())
                        if points:
                            x_coords = [p[0] for p in points]
                            y_coords = [p[1] for p in points]
                            if entity.closed:
                                x_coords.append(x_coords[0])
                                y_coords.append(y_coords[0])
                            ax.plot(x_coords, y_coords, 
                                   color=line_color, linewidth=self.config.dxf_linewidth)
                            for xi, yi in zip(x_coords, y_coords):
                                update_bounds(xi, yi)
                            entity_count += 1
                            
                except Exception as e:
                    logger.debug(f"Could not process {entity.dxftype()}: {e}")
            
            if entity_count == 0:
                raise ValueError("No renderable entities")
            
            m = self.config.dxf_margin
            ax.set_xlim(bounds['min_x'] - m, bounds['max_x'] + m)
            ax.set_ylim(bounds['min_y'] - m, bounds['max_y'] + m)
            ax.set_aspect('equal')
            
            fig.savefig(output_path, dpi=self.config.dxf_dpi, 
                       facecolor=bg_color, bbox_inches='tight', pad_inches=0)
            plt.close(fig)
            
            logger.info(f"DXF conversion complete: {entity_count} entities")
            return {
                'success': True, 
                'output_path': output_path, 
                'entity_count': entity_count,
                'color_scheme': color_scheme, 
                'bounds': bounds
            }
            
        except Exception as e:
            logger.error(f"DXF conversion failed: {e}")
            return {'success': False, 'error': str(e)}
