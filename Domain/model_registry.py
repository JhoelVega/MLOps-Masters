"""Pure model promotion policy; registry I/O remains in the MLflow adapter."""


def should_promote_champion(new_auc: float, champion_auc: float, minimum_auc: float) -> bool:
    """Promote only when the candidate meets the quality gate and improves the champion."""
    return new_auc >= minimum_auc and new_auc > champion_auc
