
import torch
from torch import nn


class ReferenceMLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":

    model = ReferenceMLP()

    print(model)

    parametros = sum(p.numel() for p in model.parameters())

    print("Total parameters:", parametros)

    imagen = torch.randn(1, 784)

    salida = model(imagen)

    print("Output shape:", salida.shape)
