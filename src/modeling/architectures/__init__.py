# src/modeling/architectures
from .baseline_models import BaselineModelBuilder
from .tree_ensembles import TreeEnsembleBuilder

try:
    from .deep_neural_net import WildfireResMLP
except Exception:
    WildfireResMLP = None
