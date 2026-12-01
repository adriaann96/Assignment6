
import torch
from torch import nn

GRUPOS = {
    0: [0, 2, 4, 6],
    1: [1, 3],
    2: [5, 7, 9],
    3: [8]
}

MAPEO_GRUPOS = {
    clase: grupo
    for grupo, clases in GRUPOS.items()
    for clase in clases
}


class Router(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 64),
            nn.ReLU(),
            nn.Linear(64, 4)
        )

    def forward(self, x):
        return self.network(x)


class Specialist(nn.Module):

    def __init__(self, ocultas, clases):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, ocultas),
            nn.ReLU(),
            nn.Linear(ocultas, clases)
        )

    def forward(self, x):
        return self.network(x)


class Hierarchy(nn.Module):

    def __init__(self):
        super().__init__()

        self.router = Router()

        self.specialists = nn.ModuleDict({
            "0": Specialist(64, 4),
            "1": Specialist(32, 2),
            "2": Specialist(32, 3)
        })

    def forward(self, x):

        grupos = self.router(x).argmax(dim=1)

        predicciones = torch.empty(
            x.size(0),
            dtype=torch.long,
            device=x.device
        )

        for grupo, clases in GRUPOS.items():

            indices = torch.where(grupos == grupo)[0]

            if indices.numel() == 0:
                continue

            if grupo == 3:
                predicciones[indices] = 8
                continue

            imagenes = x[indices]

            salidas = self.specialists[str(grupo)](imagenes)

            locales = salidas.argmax(dim=1)

            mapa = torch.tensor(
                clases,
                device=x.device
            )

            predicciones[indices] = mapa[locales]

        return predicciones


if __name__ == "__main__":

    model = Hierarchy()

    parametros_router = sum(
        p.numel() for p in model.router.parameters()
    )

    print("Router parameters:", parametros_router)

    for grupo, especialista in model.specialists.items():

        parametros = sum(
            p.numel() for p in especialista.parameters()
        )

        print("Specialist", grupo, "parameters:", parametros)

    total = sum(p.numel() for p in model.parameters())

    print("Total hierarchy parameters:", total)

    imagenes = torch.randn(5, 784)

    with torch.inference_mode():
        print("Predictions:", model(imagenes))
