"""Automatic, issue-dated forecasts of protection-period demand."""

from .automatic import Decision, Policy, select_recipe
from .forecast import InventoryForecast, forecast_inventory
from .providers import Issued, local_provider
from .support import check_loss_support

__all__ = [
    "Decision",
    "InventoryForecast",
    "Issued",
    "Policy",
    "check_loss_support",
    "forecast_inventory",
    "local_provider",
    "select_recipe",
]
