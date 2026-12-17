import argparse
import os
import sys
from pathlib import Path
from time import perf_counter

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch

from config import Configuracion
from dataset import FIN, INICIO, RELLENO, leer_pares, separar, tokenizadores
from model import Traductor


def cargar(ruta, dispositivo):
    estado = torch.load(ruta, map_location="cpu", weights_only=True)
    firma = estado["firma"]
    ajustes = Configuracion(**firma["ajustes"])
    ingles, espanol, huella = tokenizadores("original" if ajustes.clasico else "bpe")
    if huella != firma["vocabulario"]:
        raise ValueError("El tokenizador no corresponde a estos pesos.")
    modelo = Traductor(ajustes, ingles.get_vocab_size(), espanol.get_vocab_size())
    modelo.load_state_dict(estado["modelo"])
    return modelo.eval().to(dispositivo), ingles, espanol


class Sesion:
    def __init__(self, modelo):
        self.modelo = modelo
        self.dispositivo = modelo.origen.weight.device
        self.cache = {}
        self.leidos = 0
        self.generados = []
        self.terminada = False
        self.memoria = None
        self.visibles = None
        if modelo.ajustes.espera:
            self.leer(INICIO)

    def tensor(self, valores):
        return torch.tensor([valores], dtype=torch.long, device=self.dispositivo)

    @torch.inference_mode()
    def leer(self, token):
        nuevo = self.modelo.leer_token(self.tensor([token]), self.leidos, self.cache)
        self.memoria = nuevo if self.memoria is None else torch.cat((self.memoria, nuevo), dim=1)
        self.leidos += 1
        self.visibles = torch.ones((1, 1, 1, self.leidos), device=self.dispositivo, dtype=torch.bool)

    def escribir(self):
        paso = len(self.generados)
        anterior = self.generados[-1] if paso else INICIO
        salida = self.modelo.decodificar(
            self.tensor([anterior]), self.memoria, self.visibles, paso, self.cache
        )[0, -1]
        salida[[INICIO, RELLENO]] = -torch.inf
        siguiente = int(salida.argmax())
        if siguiente == FIN:
            self.terminada = True
        else:
            self.generados.append(siguiente)
            self.terminada = len(self.generados) >= self.modelo.ajustes.longitud

    @torch.inference_mode()
    def recibir(self, tokens, final=False):
        ajustes = self.modelo.ajustes
        if self.terminada:
            return self.generados.copy()
        if ajustes.espera:
            if self.leidos + len(tokens) + 1 > ajustes.longitud:
                raise ValueError("Entrada demasiado larga. Divide el texto en frases.")
            for token in tokens:
                self.leer(token)
                if self.leidos - 1 >= ajustes.espera + len(self.generados):
                    self.escribir()
                    if self.terminada:
                        return self.generados.copy()
            if final:
                self.leer(FIN)
        else:
            if not final:
                raise ValueError("Se requieren pesos entrenados con --espera para recibir fragmentos.")
            if len(tokens) + 2 > ajustes.longitud:
                raise ValueError("Entrada demasiado larga. Divide el texto en frases.")
            self.memoria, self.visibles = self.modelo.codificar(self.tensor([INICIO, *tokens, FIN]))
        if final:
            while not self.terminada:
                self.escribir()
        return self.generados.copy()


def traducir(modelo, ingles, espanol, texto):
    tokens = ingles.encode(texto).ids
    return espanol.decode(Sesion(modelo).recibir(tokens, final=True), skip_special_tokens=False)


def flujo(modelo, ingles, espanol, lineas):
    if not modelo.ajustes.espera:
        raise ValueError("Entrena con --espera 5 antes de usar --flujo.")
    sesion = Sesion(modelo)
    for linea in lineas:
        fragmento = linea.strip()
        if not fragmento:
            break
        texto = (" " if sesion.leidos > 1 else "") + fragmento
        resultado = sesion.recibir(ingles.encode(texto).ids)
        print(espanol.decode(resultado, skip_special_tokens=False).rstrip("\ufffd"), flush=True)
        if sesion.terminada:
            return
    print(espanol.decode(sesion.recibir([], final=True), skip_special_tokens=False))


def evaluar(modelo, ingles, espanol, cantidad, archivo):
    import sacrebleu

    _, validacion = separar(leer_pares(archivo))
    predicciones, referencias = [], []
    inicio = perf_counter()
    for origen, referencia in validacion:
        if len(ingles.encode(origen).ids) + 2 > modelo.ajustes.longitud:
            continue
        predicciones.append(traducir(modelo, ingles, espanol, origen))
        referencias.append(referencia)
        if len(referencias) >= cantidad:
            break
    if not referencias:
        raise ValueError("No hay frases de validación con esa longitud.")
    segundos = perf_counter() - inicio
    print(f"{len(referencias)} frases | {1000 * segundos / len(referencias):.1f} ms/frase")
    print(sacrebleu.corpus_bleu(predicciones, [referencias]))
    print(sacrebleu.corpus_chrf(predicciones, [referencias]))


if __name__ == "__main__":
    opciones = argparse.ArgumentParser()
    opciones.add_argument("pesos", type=Path)
    opciones.add_argument("--dispositivo", choices=["cpu", "cuda"], default="cpu")
    opciones.add_argument("--archivo", type=Path)
    modo = opciones.add_mutually_exclusive_group(required=True)
    modo.add_argument("--texto")
    modo.add_argument("--flujo", action="store_true")
    modo.add_argument("--evaluar", type=int)
    argumentos = opciones.parse_args()
    componentes = cargar(argumentos.pesos, argumentos.dispositivo)
    if argumentos.flujo:
        flujo(*componentes, sys.stdin)
    elif argumentos.texto:
        print(traducir(*componentes, argumentos.texto))
    elif argumentos.evaluar and argumentos.evaluar > 0:
        evaluar(*componentes, argumentos.evaluar, argumentos.archivo)
    else:
        opciones.error("Proporciona un texto o un número positivo de ejemplos.")
