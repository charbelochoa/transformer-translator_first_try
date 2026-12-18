from dataclasses import dataclass


@dataclass(frozen=True)
class Configuracion:
    longitud: int = 128
    dimension: int = 384
    cabezas: int = 6
    capas_origen: int = 4
    capas_destino: int = 2
    interior: int = 1024
    abandono: float = 0.1
    espera: int = 0
    clasico: bool = False

    def __post_init__(self):
        if self.dimension % self.cabezas or self.dimension % 2:
            raise ValueError("La dimensión debe ser par y divisible entre las cabezas.")
        if self.longitud < 3 or not 0 <= self.espera <= self.longitud - 2:
            raise ValueError("Revisa la longitud y la espera del modelo.")


def configurar(perfil, longitud, espera):
    if perfil == "v2":
        return Configuracion(longitud, 512, 8, 6, 4, 1408, espera=espera)
    if perfil == "original":
        if longitud > 350 or espera:
            raise ValueError("El modelo original requiere longitud ≤ 350 y espera 0.")
        return Configuracion(longitud, 512, 8, 6, 6, 2048, clasico=True)
    if perfil == "prueba":
        return Configuracion(longitud, 64, 4, 1, 1, 128, espera=espera)
    return Configuracion(longitud=longitud, espera=espera)
