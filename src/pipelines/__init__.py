"""
Pipelines Package for Wildfire Forecasting System.
Handles end-to-end dataset assembly, feature integration, and training workflow.
"""

from .build_training_dataset import WildfireDatasetPipeline

__all__ = ["WildfireDatasetPipeline"]

