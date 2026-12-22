import torch


def calculate_ade(predictions, targets):
    """
    Average Displacement Error (metres).
    """
    distances = torch.linalg.vector_norm(
        predictions - targets,
        dim=-1
    )

    return distances.mean().item()


def calculate_fde(predictions, targets):
    """
    Final Displacement Error (metres).
    """
    distances = torch.linalg.vector_norm(
        predictions[:, -1] - targets[:, -1],
        dim=-1
    )

    return distances.mean().item()