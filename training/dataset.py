import numpy as np
import torch
from torch.utils.data import Dataset


class TrajectoryDataset(Dataset):

    def __init__(self, file_path):

        data = np.load(file_path)

        self.inputs = torch.tensor(
            data["inputs"], dtype=torch.float32
        )

        self.targets = torch.tensor(
            data["targets"], dtype=torch.float32
        )

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        return self.inputs[index], self.targets[index]