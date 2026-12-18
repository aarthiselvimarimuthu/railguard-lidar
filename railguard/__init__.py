"""RailGuard - LiDAR track-obstacle detection for Indian Railways (research prototype)."""
from .io_utils import load_config, load_points
from .pipeline import RailGuard, FrameResult

__all__ = ["RailGuard", "FrameResult", "load_config", "load_points"]
__version__ = "0.1.0"
