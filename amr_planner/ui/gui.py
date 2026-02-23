# -*- coding: utf-8 -*-
"""
AMR Planner - Main GUI Application
===================================
Tkinter-based GUI for the AMR preprocessing pipeline.
"""

import math
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from ..config import PipelineConfig, PipelineState
from ..enums import PipelineStage
from ..models import Location, Position, Pose
from ..converters import DXFConverter, ImageCleaner
from ..planning import ThetaStarPlanner, WaypointManager
from ..simulation import AMRSimulator
from .waypoint_placer import InteractiveWaypointPlacer

logger = logging.getLogger(__name__)


class AMRPipelineGUI:
    """Main GUI application for AMR preprocessing pipeline."""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("AMR Preprocessing Pipeline v5.0 - Theta*")
        self.root.geometry("1400x900")
        
        # Initialize state and components
        self.state = PipelineState()
        self.config = self.state.config
        
        # Initialize all components
        self.dxf_converter = DXFConverter(self.config)
        self.image_cleaner = ImageCleaner(self.config)
        self.waypoint_manager = WaypointManager(self.config)
        self.path_planner = ThetaStarPlanner(self.config)
        self.simulator = AMRSimulator(self.config)
        self.waypoint_placer = InteractiveWaypointPlacer(self.config)
        
        # File handling
        self.input_file: Optional[str] = None
        self.working_dir = Path("./amr_pipeline_output")
        self.working_dir.mkdir(exist_ok=True)
        
        # Path data
        self.path_segments: List[Tuple[str, str, List[Tuple[int, int]]]] = []
        self.current_path: List[Tuple[int, int]] = []
        
        # Simulation state
        self.simulation_running = False
        self.animation_id = None
        self.waypoint_placement_active = False
        
        # Build UI
        self._create_menu()
        self._create_layout()
    
    def _create_menu(self) -> None:
        """Create the application menu bar."""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Open DXF...", command=self._select_dxf)
        file_menu.add_command(label="Open Image...", command=self._select_image)
        file_menu.add_separator()
        file_menu.add_command(label="Import JSON...", command=self._import_json)
        file_menu.add_command(label="Export JSON...", command=self._export_json)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)
        
        # Tools menu
        tools_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Tools", menu=tools_menu)
        tools_menu.add_command(label="Plan Mission", command=self._plan_mission)
        tools_menu.add_command(label="Debug Map", command=self._debug_map)
        
        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="About", command=self._show_about)
    
    def _create_layout(self) -> None:
        """Create the main application layout."""
        paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Left panel - controls
        left = ttk.Frame(paned, width=350)
        paned.add(left, weight=0)
        
        # Right panel - preview
        right = ttk.Frame(paned)
        paned.add(right, weight=1)
        
        # Notebook for tabs
        self.notebook = ttk.Notebook(left)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        self._create_pipeline_tab()
        self._create_waypoints_tab()
        self._create_settings_tab()
        self._create_preview(right)
        
        # Status bar
        self.status_var = tk.StringVar(value="Ready - Using Theta* Algorithm")
        ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, 
                 anchor=tk.W).pack(side=tk.BOTTOM, fill=tk.X)
    
    def _create_pipeline_tab(self) -> None:
        """Create the pipeline control tab."""
        frame = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(frame, text="Pipeline")
        
        # File selection
        file_frame = ttk.LabelFrame(frame, text="Input File", padding=10)
        file_frame.pack(fill=tk.X, pady=5)
        self.file_label = ttk.Label(file_frame, text="No file selected")
        self.file_label.pack(fill=tk.X)
        
        btn_frame = ttk.Frame(file_frame)
        btn_frame.pack(fill=tk.X, pady=5)
        ttk.Button(btn_frame, text="Select DXF", command=self._select_dxf).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Select Image", command=self._select_image).pack(side=tk.LEFT, padx=2)
        
        # Pipeline stages
        stages_frame = ttk.LabelFrame(frame, text="Pipeline Stages", padding=10)
        stages_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.stage_vars: Dict[PipelineStage, tk.BooleanVar] = {}
        stages = [
            ("DXF Conversion", PipelineStage.DXF_CONVERSION),
            ("Image Cleanup", PipelineStage.IMAGE_CLEANUP),
            ("Waypoint Placement", PipelineStage.WAYPOINT_PLACEMENT),
            ("Path Planning (Theta*)", PipelineStage.PATH_PLANNING)
        ]
        
        for name, stage in stages:
            f = ttk.Frame(stages_frame)
            f.pack(fill=tk.X, pady=2)
            var = tk.BooleanVar(value=False)
            self.stage_vars[stage] = var
            ttk.Checkbutton(f, text=name, variable=var, state='disabled').pack(side=tk.LEFT)
            ttk.Button(f, text="Run", width=8, 
                      command=lambda s=stage: self._run_stage(s)).pack(side=tk.RIGHT)
        
        ttk.Button(stages_frame, text="Run All", command=self._run_all).pack(fill=tk.X, pady=10)
        
        # Results
        results_frame = ttk.LabelFrame(frame, text="Results", padding=5)
        results_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        self.results_text = tk.Text(results_frame, height=8, wrap=tk.WORD)
        self.results_text.pack(fill=tk.BOTH, expand=True)
    
    def _create_waypoints_tab(self) -> None:
        """Create the waypoints control tab."""
        frame = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(frame, text="Waypoints")
        
        # Waypoint type selection
        type_frame = ttk.LabelFrame(frame, text="Waypoint Type", padding=10)
        type_frame.pack(fill=tk.X, pady=5)
        self.wp_type_var = tk.StringVar(value='station')
        for t in ['station', 'pickup', 'dropoff', 'charging', 'junction', 'room']:
            ttk.Radiobutton(type_frame, text=t.title(), variable=self.wp_type_var, 
                           value=t, command=self._update_wp_type).pack(anchor=tk.W)
        
        # Waypoint list
        list_frame = ttk.LabelFrame(frame, text="Placed Waypoints", padding=10)
        list_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        self.wp_listbox = tk.Listbox(list_frame, height=8)
        self.wp_listbox.pack(fill=tk.BOTH, expand=True)
        
        # Control buttons
        ctrl = ttk.Frame(frame)
        ctrl.pack(fill=tk.X, pady=5)
        ttk.Button(ctrl, text="Undo", command=self._undo_wp).pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl, text="Clear", command=self._clear_wps).pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl, text="Save", command=self._save_wps).pack(side=tk.RIGHT, padx=2)
        
        # Mission mode
        mission_frame = ttk.LabelFrame(frame, text="Mission Mode", padding=10)
        mission_frame.pack(fill=tk.X, pady=5)
        self.mission_var = tk.StringVar(value='single')
        for text, value in [("Single Path", 'single'), ("Visit All", 'visit_all'), ("Optimized", 'optimized')]:
            ttk.Radiobutton(mission_frame, text=text, variable=self.mission_var, value=value).pack(anchor=tk.W)
        ttk.Button(mission_frame, text="Plan Mission", command=self._plan_mission).pack(fill=tk.X, pady=5)
    
    def _create_settings_tab(self) -> None:
        """Create the settings tab."""
        frame = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(frame, text="Settings")
        
        # Path Planning settings
        pp = ttk.LabelFrame(frame, text="Path Planning (Theta*)", padding=10)
        pp.pack(fill=tk.X, pady=5)
        
        ttk.Label(pp, text="Grid Size:").grid(row=0, column=0, sticky=tk.W)
        self.grid_size_var = tk.IntVar(value=self.config.grid_size)
        ttk.Spinbox(pp, from_=5, to=50, textvariable=self.grid_size_var, width=10).grid(row=0, column=1)
        
        ttk.Label(pp, text="Turn Radius:").grid(row=1, column=0, sticky=tk.W)
        self.turn_radius_var = tk.IntVar(value=self.config.turn_radius)
        ttk.Spinbox(pp, from_=10, to=100, textvariable=self.turn_radius_var, width=10).grid(row=1, column=1)
        
        self.smoothing_var = tk.BooleanVar(value=self.config.path_smoothing)
        ttk.Checkbutton(pp, text="Path Smoothing", variable=self.smoothing_var).grid(row=2, column=0, columnspan=2, sticky=tk.W)
        
        # Coordinate settings
        coord = ttk.LabelFrame(frame, text="Coordinates", padding=10)
        coord.pack(fill=tk.X, pady=5)
        
        ttk.Label(coord, text="Pixels/Meter:").grid(row=0, column=0, sticky=tk.W)
        self.ppm_var = tk.DoubleVar(value=self.config.pixels_per_meter)
        ttk.Spinbox(coord, from_=10, to=200, textvariable=self.ppm_var, width=10).grid(row=0, column=1)
        
        self.coord_var = tk.StringVar(value=self.config.coordinate_system)
        ttk.Radiobutton(coord, text="Pixels", variable=self.coord_var, value="pixels").grid(row=1, column=0)
        ttk.Radiobutton(coord, text="Meters", variable=self.coord_var, value="meters").grid(row=1, column=1)
        
        ttk.Button(frame, text="Apply Settings", command=self._apply_settings).pack(fill=tk.X, pady=10)
    
    def _create_preview(self, parent: ttk.Frame) -> None:
        """Create the map preview area."""
        preview = ttk.LabelFrame(parent, text="Preview", padding=5)
        preview.pack(fill=tk.BOTH, expand=True)
        
        # Matplotlib figure
        self.fig = Figure(figsize=(8, 8), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_aspect('equal')
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=preview)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect('button_press_event', self._on_click)
        
        # Simulation controls
        ctrl = ttk.Frame(preview)
        ctrl.pack(fill=tk.X, pady=5)
        ttk.Button(ctrl, text="▶ Play", command=self._run_sim).pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl, text="⏸ Pause", command=self._pause_sim).pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl, text="⏹ Stop", command=self._stop_sim).pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl, text="🔄 Reset", command=self._reset_sim).pack(side=tk.LEFT, padx=2)
    
    def _select_dxf(self) -> None:
        """Open file dialog for DXF selection."""
        path = filedialog.askopenfilename(filetypes=[("DXF", "*.dxf")])
        if path:
            self.input_file = path
            self.file_label.config(text=Path(path).name)
    
    def _select_image(self) -> None:
        """Open file dialog for image selection."""
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp")])
        if path:
            self.input_file = path
            self.file_label.config(text=Path(path).name)
            self.state.set_stage_complete(PipelineStage.DXF_CONVERSION, {'output_path': path})
            self.stage_vars[PipelineStage.DXF_CONVERSION].set(True)
            
            # Auto-run image cleanup for direct image input (handles JPEG noise)
            cleaned_path = str(self.working_dir / "cleaned.png")
            result = self.image_cleaner.clean_image(path, cleaned_path)
            if result['success']:
                self.state.set_stage_complete(PipelineStage.IMAGE_CLEANUP, result)
                self.stage_vars[PipelineStage.IMAGE_CLEANUP].set(True)
                self._log("Image cleaned automatically")
                
                # Enable waypoint placement with cleaned map
                if self.waypoint_placer.load_map(cleaned_path):
                    self.waypoint_placement_active = True
                    self.state.set_stage_complete(PipelineStage.WAYPOINT_PLACEMENT, {})
                    self.stage_vars[PipelineStage.WAYPOINT_PLACEMENT].set(True)
                    self._log("Click on map to place waypoints")
                
                self._update_preview(cleaned_path)
            else:
                # Fallback: show original image
                self._update_preview(path)
                self._log(f"Cleanup failed: {result.get('error', 'unknown')}, using original")
    
    def _run_stage(self, stage: PipelineStage) -> None:
        """Run a specific pipeline stage."""
        try:
            self.status_var.set(f"Running {stage.value}...")
            self.root.update_idletasks()
            
            if stage == PipelineStage.DXF_CONVERSION:
                if not self.input_file or not self.input_file.endswith('.dxf'):
                    messagebox.showerror("Error", "Select a DXF file first")
                    return
                output = str(self.working_dir / "converted.png")
                result = self.dxf_converter.convert_dxf_to_png(self.input_file, output)
                if result['success']:
                    self.state.set_stage_complete(stage, result)
                    self.stage_vars[stage].set(True)
                    self._update_preview(output)
                    self._log(f"DXF converted: {result['entity_count']} entities")
                    
            elif stage == PipelineStage.IMAGE_CLEANUP:
                if not self.state.is_stage_complete(PipelineStage.DXF_CONVERSION):
                    messagebox.showerror("Error", "Run DXF conversion first")
                    return
                input_path = self.state.get_stage_data(PipelineStage.DXF_CONVERSION)['output_path']
                output = str(self.working_dir / "cleaned.png")
                result = self.image_cleaner.clean_image(input_path, output)
                if result['success']:
                    self.state.set_stage_complete(stage, result)
                    self.stage_vars[stage].set(True)
                    self._update_preview(output)
                    self._log("Image cleanup complete")
                    
            elif stage == PipelineStage.WAYPOINT_PLACEMENT:
                if not self.state.is_stage_complete(PipelineStage.IMAGE_CLEANUP):
                    messagebox.showerror("Error", "Run image cleanup first")
                    return
                map_path = self.state.get_stage_data(PipelineStage.IMAGE_CLEANUP)['output_path']
                if self.waypoint_placer.load_map(map_path):
                    self.waypoint_placement_active = True
                    self._update_preview(map_path)
                    self._log("Click on map to place waypoints")
                    self.state.set_stage_complete(stage, {})
                    self.stage_vars[stage].set(True)
                    
            elif stage == PipelineStage.PATH_PLANNING:
                self._plan_mission()
            
            self.status_var.set("Ready - Using Theta* Algorithm")
            
        except Exception as e:
            logger.error(f"Stage failed: {e}")
            self._log(f"Error: {e}")
    
    def _run_all(self) -> None:
        """Run all pending pipeline stages."""
        for stage in [PipelineStage.DXF_CONVERSION, PipelineStage.IMAGE_CLEANUP, PipelineStage.WAYPOINT_PLACEMENT]:
            if not self.state.is_stage_complete(stage):
                self._run_stage(stage)
    
    def _on_click(self, event) -> None:
        """Handle click events on the preview canvas."""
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
    
    def _update_wp_type(self) -> None:
        """Update the current waypoint type."""
        self.waypoint_placer.current_type = self.wp_type_var.get()
    
    def _undo_wp(self) -> None:
        """Undo the last waypoint."""
        if self.waypoint_placer.remove_last_waypoint():
            self.wp_listbox.delete(tk.END)
            self._update_wp_display()
    
    def _clear_wps(self) -> None:
        """Clear all waypoints."""
        if messagebox.askyesno("Confirm", "Clear all waypoints?"):
            self.waypoint_placer.clear_waypoints()
            self.wp_listbox.delete(0, tk.END)
            self._update_wp_display()
    
    def _save_wps(self) -> None:
        """Save waypoints to file."""
        if self.waypoint_placer.save_waypoints(str(self.working_dir / "waypoints.pkl")):
            self._log(f"Saved {len(self.waypoint_placer.waypoints)} waypoints")
    
    def _plan_mission(self) -> None:
        """Plan the mission path using Theta*."""
        try:
            waypoints = self.waypoint_placer.waypoints
            if len(waypoints) < 2:
                messagebox.showerror("Error", "Need at least 2 waypoints")
                return
            
            # Get map path
            if self.state.is_stage_complete(PipelineStage.IMAGE_CLEANUP):
                map_path = self.state.get_stage_data(PipelineStage.IMAGE_CLEANUP)['output_path']
            elif self.state.is_stage_complete(PipelineStage.DXF_CONVERSION):
                map_path = self.state.get_stage_data(PipelineStage.DXF_CONVERSION)['output_path']
            else:
                messagebox.showerror("Error", "No map available")
                return
            
            # Convert waypoint dicts to Location objects
            locations = []
            for wp in waypoints:
                pos = Position(X=float(wp['x']), Y=float(wp['y']), Z=0.0)
                pose = Pose(Position=pos, Theta=wp.get('orientation', 0.0))
                locations.append(Location(ID=wp['id'], Name=wp['name'], Pose=pose, waypoint_type=wp['type']))
            
            # Load map into planner
            if not self.path_planner.load_map_and_waypoints(map_path, locations):
                messagebox.showerror("Error", "Failed to load map")
                return
            
            # Optimize order if requested
            if self.mission_var.get() == 'optimized':
                locations = self.path_planner.optimize_waypoint_order(locations)
            
            # Plan paths between waypoints
            self.path_segments = []
            self.current_path = []
            
            for i in range(len(locations) - 1):
                path = self.path_planner.plan_single_path(locations[i], locations[i + 1])
                if path:
                    self.path_segments.append((locations[i].ID, locations[i + 1].ID, path))
                    self.current_path.extend(path)
                    
                    # Detect edge types
                    edge_segments = self.path_planner.detect_edge_types(path)
                    self.path_planner.edge_segments[(locations[i].ID, locations[i + 1].ID)] = edge_segments
            
            if self.current_path:
                self.simulator.set_path(self.current_path)
                self._update_path_display()
                self._log(f"Theta* planned: {len(self.path_segments)} segments, {len(self.current_path)} points")
                self.state.set_stage_complete(PipelineStage.PATH_PLANNING, {})
                self.stage_vars[PipelineStage.PATH_PLANNING].set(True)
                
        except Exception as e:
            logger.error(f"Planning failed: {e}")
            self._log(f"Error: {e}")
    
    def _update_preview(self, path: str) -> None:
        """Update the preview with a new image."""
        try:
            img = cv2.imread(path)
            if img is not None:
                self.ax.clear()
                self.ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                self.ax.set_aspect('equal')
                self.canvas.draw()
        except Exception as e:
            logger.error(f"Preview failed: {e}")
    
    def _update_wp_display(self) -> None:
        """Update waypoint display on the preview."""
        if not self.waypoint_placer.waypoints:
            return
            
        # Get map path
        if self.state.is_stage_complete(PipelineStage.IMAGE_CLEANUP):
            map_path = self.state.get_stage_data(PipelineStage.IMAGE_CLEANUP)['output_path']
        elif self.state.is_stage_complete(PipelineStage.DXF_CONVERSION):
            map_path = self.state.get_stage_data(PipelineStage.DXF_CONVERSION)['output_path']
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
                self.ax.annotate(wp['id'], (wp['x'], wp['y']), textcoords="offset points", 
                               xytext=(0, -25), ha='center', fontsize=8, fontweight='bold')
            
            self.ax.set_aspect('equal')
            self.canvas.draw()
            
        except Exception as e:
            logger.error(f"Display failed: {e}")
    
    def _update_path_display(self) -> None:
        """Update the path display on preview."""
        self._update_wp_display()
        if self.current_path:
            self.ax.plot([p[0] for p in self.current_path], [p[1] for p in self.current_path], 
                        'b-', lw=2, alpha=0.7)
        self.canvas.draw()
    
    def _run_sim(self) -> None:
        """Start simulation."""
        if not self.current_path:
            messagebox.showerror("Error", "No path to simulate")
            return
        self.simulation_running = True
        self.simulator.start()
        self._animate()
    
    def _pause_sim(self) -> None:
        """Pause simulation."""
        self.simulation_running = False
        self.simulator.stop()
    
    def _stop_sim(self) -> None:
        """Stop simulation."""
        self.simulation_running = False
        self.simulator.stop()
        if self.animation_id:
            self.root.after_cancel(self.animation_id)
    
    def _reset_sim(self) -> None:
        """Reset simulation."""
        self._stop_sim()
        self.simulator.reset()
        self._update_path_display()
    
    def _animate(self) -> None:
        """Animation loop for simulation."""
        if not self.simulation_running:
            return
        if self.simulator.update(1.0 / self.config.simulation_fps):
            self._draw_robot()
            self.animation_id = self.root.after(int(1000 / self.config.simulation_fps), self._animate)
        else:
            self.simulation_running = False
            self._log("Simulation complete")
    
    def _draw_robot(self) -> None:
        """Draw the robot on the preview."""
        if self.simulator.position is None:
            return
        self._update_path_display()
        x, y = self.simulator.position
        self.ax.add_patch(Circle((x, y), self.config.robot_radius, color='red', alpha=0.8))
        dx = math.cos(self.simulator.orientation) * self.config.robot_radius * 1.5
        dy = math.sin(self.simulator.orientation) * self.config.robot_radius * 1.5
        self.ax.arrow(x, y, dx, dy, head_width=8, head_length=5, fc='darkred', ec='darkred')
        self.canvas.draw()
    
    def _import_json(self) -> None:
        """Import waypoints from JSON."""
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if path:
            try:
                import json
                with open(path) as f:
                    data = json.load(f)
                if 'Locations' in data:
                    self.waypoint_placer.waypoints = []
                    self.wp_listbox.delete(0, tk.END)
                    for loc in data['Locations']:
                        wp = {
                            'id': loc['ID'],
                            'name': loc['Name'],
                            'type': loc.get('Type', 'station'),
                            'x': loc['Pose']['Position']['X'],
                            'y': loc['Pose']['Position']['Y'],
                            'orientation': loc['Pose'].get('Theta', 0.0),
                            'dwell_time': loc.get('DwellTime', 2.0)
                        }
                        self.waypoint_placer.waypoints.append(wp)
                        self.wp_listbox.insert(tk.END, f"{wp['id']}: {wp['name']}")
                    self._update_wp_display()
                    self._log(f"Imported {len(data['Locations'])} waypoints")
            except Exception as e:
                messagebox.showerror("Error", f"Import failed: {e}")
    
    def _export_json(self) -> None:
        """Export waypoints and paths to JSON."""
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
        if path:
            # Prepare waypoint manager
            self.waypoint_manager.waypoints = []
            for wp in self.waypoint_placer.waypoints:
                pos = Position(X=float(wp['x']), Y=float(wp['y']), Z=0.0)
                pose = Pose(Position=pos, Theta=wp.get('orientation', 0.0))
                self.waypoint_manager.waypoints.append(
                    Location(ID=wp['id'], Name=wp['name'], Pose=pose, waypoint_type=wp['type'])
                )
            self.waypoint_manager.set_path_segments(self.path_segments)
            self.waypoint_manager.set_edge_segments(getattr(self.path_planner, 'edge_segments', {}))
            
            result = self.waypoint_manager.export_waypoints_json(path)
            if result['success']:
                self._log(f"Exported to {path}")
            else:
                messagebox.showerror("Error", f"Export failed: {result.get('error')}")
    
    def _apply_settings(self) -> None:
        """Apply settings changes."""
        self.config.grid_size = self.grid_size_var.get()
        self.config.turn_radius = self.turn_radius_var.get()
        self.config.path_smoothing = self.smoothing_var.get()
        self.config.pixels_per_meter = self.ppm_var.get()
        self.config.coordinate_system = self.coord_var.get()
        self._log("Settings applied")
    
    def _debug_map(self) -> None:
        """Show debug visualization of map processing."""
        if self.path_planner.original_map is None:
            messagebox.showerror("Error", "No map loaded in planner")
            return
        try:
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            
            axes[0, 0].imshow(self.path_planner.original_map, cmap='gray')
            axes[0, 0].set_title("Original")
            axes[0, 0].axis('off')
            
            axes[0, 1].imshow(self.path_planner.binary_map, cmap='gray')
            axes[0, 1].set_title("Binary")
            axes[0, 1].axis('off')
            
            axes[0, 2].imshow(self.path_planner.danger_zone, cmap='gray')
            axes[0, 2].set_title("Danger Zone")
            axes[0, 2].axis('off')
            
            axes[1, 0].imshow(self.path_planner.occupancy_grid.astype(np.uint8) * 255, cmap='gray')
            axes[1, 0].set_title("Occupancy Grid")
            axes[1, 0].axis('off')
            
            penalty = np.ma.masked_where(
                self.path_planner.penalty_grid == float('inf'), 
                self.path_planner.penalty_grid
            )
            im = axes[1, 1].imshow(penalty, cmap='RdYlGn_r', vmin=0, vmax=20)
            axes[1, 1].set_title("Penalty Grid")
            axes[1, 1].axis('off')
            plt.colorbar(im, ax=axes[1, 1], fraction=0.046)
            
            axes[1, 2].imshow(self.path_planner.distance_map, cmap='hot')
            axes[1, 2].set_title("Distance Transform")
            axes[1, 2].axis('off')
            
            plt.tight_layout()
            plt.savefig(str(self.working_dir / 'debug.png'), dpi=150)
            plt.show()
            self._log("Debug visualization saved")
            
        except Exception as e:
            messagebox.showerror("Error", f"Debug failed: {e}")
    
    def _show_about(self) -> None:
        """Show about dialog."""
        messagebox.showinfo("About", 
            "AMR Pipeline v5.0\n\n"
            "Now with Theta* Algorithm!\n\n"
            "Features:\n"
            "• DXF/Image conversion\n"
            "• Waypoint placement\n"
            "• Theta* path planning\n"
            "• Any-angle paths\n"
            "• Bezier smoothing\n"
            "• Robot simulation\n\n"
            "© 2024 AMR Systems"
        )
    
    def _log(self, msg: str) -> None:
        """Log a message to the results text area."""
        self.results_text.insert(tk.END, f"{msg}\n")
        self.results_text.see(tk.END)
        logger.info(msg)
    
    def run(self) -> None:
        """Run the application main loop."""
        self.root.mainloop()
