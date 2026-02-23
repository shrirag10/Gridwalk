#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AMR Mission Planner v5.0 - Theta* Edition
==========================================
Launch the AMR preprocessing pipeline GUI.

This version uses the Theta* algorithm for any-angle path planning,
producing smoother, more realistic robot paths compared to A*.
"""

import sys
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('amr_planner.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('amr_planner')


def main():
    """Main entry point for the AMR planner application."""
    print("\n" + "=" * 60)
    print("  AMR Preprocessing Pipeline v5.0 - Theta* Edition")
    print("  Industrial Floor Line Feeding & Material Flow")
    print("=" * 60 + "\n")
    
    print("Features:")
    print("  ✅ DXF/Image conversion")
    print("  ✅ Interactive waypoint placement")
    print("  ✅ Theta* path planning (any-angle)")
    print("  ✅ Bezier curve smoothing")
    print("  ✅ Edge types: Straight/Bezier/Pivot")
    print("  ✅ Metric/pixel export")
    print("  ✅ Robot simulation\n")
    
    print("Improvements over v4.0:")
    print("  🔹 Theta* replaces A* for smoother paths")
    print("  🔹 Modular codebase for maintainability")
    print("  🔹 Type hints throughout")
    print("  🔹 Better error handling\n")
    
    try:
        from amr_planner import AMRPipelineGUI
        
        app = AMRPipelineGUI()
        app.run()
        
    except ImportError as e:
        logger.error(f"Import error: {e}")
        print(f"\nError: Could not import required modules: {e}")
        print("Make sure all dependencies are installed:")
        print("  pip install -r requirements.txt")
        sys.exit(1)
        
    except Exception as e:
        logger.error(f"Application failed: {e}", exc_info=True)
        print(f"\nError: {e}")
        input("Press Enter to exit...")
        sys.exit(1)


if __name__ == "__main__":
    main()
