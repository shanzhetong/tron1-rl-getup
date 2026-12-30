"""Small dependency-free helpers for reset curricula."""


def linear_curriculum_fraction(
    iteration, start_epoch, end_epoch, start_fraction, end_fraction
):
    """Linearly schedule a reset fraction after a delayed start."""
    if iteration < start_epoch:
        return 0.0
    if end_epoch <= start_epoch:
        return float(end_fraction)
    progress = min(max((iteration - start_epoch) / (end_epoch - start_epoch), 0.0), 1.0)
    return float(start_fraction + progress * (end_fraction - start_fraction))
