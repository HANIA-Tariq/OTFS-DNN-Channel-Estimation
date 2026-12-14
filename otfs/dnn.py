"""The DNN of Fig. 3 (PyTorch): 2(lm+1)N = 80 inputs -> 256 -> 128 -> 2(1+3P) = 14 outputs, ReLU."""
import numpy as np
import torch
import torch.nn as nn
from .config import HIDDEN


def make_net():
    """Fully connected network with two ReLU hidden layers and a linear output layer."""
    return nn.Sequential(nn.Linear(80, HIDDEN[0]), nn.ReLU(),
                         nn.Linear(HIDDEN[0], HIDDEN[1]), nn.ReLU(),
                         nn.Linear(HIDDEN[1], 14))


class DNNEstimator:
    """Trained network plus the input/output scaling used in training."""

    def __init__(self, net, mx, sx, my, sy):
        self.net, self.mx, self.sx, self.my, self.sy = net.eval(), mx, sx, my, sy

    def predict(self, X):
        """DNN inputs (B, 80) -> raw outputs (B, 14)."""
        with torch.no_grad():
            z = self.net(torch.from_numpy(((X - self.mx) / self.sx).astype(np.float32))).numpy()
        return z * self.sy + self.my

    def save(self, path):
        torch.save(dict(state=self.net.state_dict(), mx=self.mx, sx=self.sx, my=self.my, sy=self.sy), path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, weights_only=False)
        net = make_net()
        net.load_state_dict(d["state"])
        return cls(net, d["mx"], d["sx"], d["my"], d["sy"])
