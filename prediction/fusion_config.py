
# ROADWISE Adaptive Fusion Configuration
# Weights selected using the validation dataset.

FUSION_WEIGHTS = {
    "stable": 0.2,
    "changing_speed": 0.4,
    "turning": 0.2
}

def get_fusion_weight(behavior):
    return FUSION_WEIGHTS.get(behavior, 0.0)
