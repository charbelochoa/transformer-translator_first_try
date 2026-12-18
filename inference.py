import argparse
import os
import sys
from pathlib import Path
from time import perf_counter

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch

from config import Configuracion
from dataset import (
    DESCONOCIDO,
    DIRECCIONES,
    FIN,
    INICIO,
    RELLENO,
    ampliar,
    leer_pares,
    separar,
    tokenizadores,
)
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
    def __init__(self, modelo, direccion="en-es"):
        if direccion not in DIRECCIONES or (modelo.ajustes.clasico and direccion != "en-es"):
            raise ValueError("El modelo no admite esa dirección de traducción.")
        self.marca = INICIO if modelo.ajustes.clasico else DIRECCIONES[direccion]
        self.modelo = modelo
        self.dispositivo = modelo.origen.weight.device
        self.cache = {}
        self.leidos = 0
        self.generados = []
        self.terminada = False
        self.memoria = None
        self.visibles = None
        if modelo.ajustes.espera:
            self.leer(self.marca)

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
        excluidos = [INICIO, RELLENO]
        if not self.modelo.ajustes.clasico:
            excluidos.extend([DESCONOCIDO, *DIRECCIONES.values()])
        salida[excluidos] = -torch.inf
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
            self.memoria, self.visibles = self.modelo.codificar(self.tensor([self.marca, *tokens, FIN]))
        if final:
            while not self.terminada:
                self.escribir()
        return self.generados.copy()


def seleccionar(ingles, espanol, direccion):
    return (ingles, espanol) if direccion == "en-es" else (espanol, ingles)


def traducir(modelo, ingles, espanol, texto, direccion="en-es"):
    entrada, salida = seleccionar(ingles, espanol, direccion)
    tokens = entrada.encode(texto).ids
    resultado = Sesion(modelo, direccion).recibir(tokens, final=True)
    return salida.decode(resultado, skip_special_tokens=False)


def flujo(modelo, ingles, espanol, lineas, direccion="en-es"):
    if not modelo.ajustes.espera:
        raise ValueError("Entrena con --espera 5 antes de usar --flujo.")
    entrada, salida = seleccionar(ingles, espanol, direccion)
    sesion = Sesion(modelo, direccion)
    for linea in lineas:
        fragmento = linea.strip()
        if not fragmento:
            break
        texto = (" " if sesion.leidos > 1 else "") + fragmento
        resultado = sesion.recibir(entrada.encode(texto).ids)
        print(salida.decode(resultado, skip_special_tokens=False).rstrip("\ufffd"), flush=True)
        if sesion.terminada:
            return
    print(salida.decode(sesion.recibir([], final=True), skip_special_tokens=False))


def evaluar(modelo, ingles, espanol, cantidad, archivo, direccion="en-es", corpus="libros"):
    import sacrebleu

    pares = leer_pares(archivo)
    validacion = ampliar(pares, solo_conversacion=True) if corpus == "tatoeba" else separar(pares)[1]
    predicciones, referencias = [], []
    inicio = perf_counter()
    entrada, salida = seleccionar(ingles, espanol, direccion)
    for par in validacion:
        origen, referencia = seleccionar(*par, direccion)
        if len(entrada.encode(origen).ids) + 2 > modelo.ajustes.longitud:
            continue
        if (
            len(salida.encode(referencia).ids) + (1 if modelo.ajustes.clasico else 2)
            > modelo.ajustes.longitud
        ):
            continue
        predicciones.append(traducir(modelo, ingles, espanol, origen, direccion))
        referencias.append(referencia)
        if len(referencias) >= cantidad:
            break
    if not referencias:
        raise ValueError("No hay frases de validación con esa longitud.")
    segundos = perf_counter() - inicio
    print(
        f"{corpus} | {direccion} | {len(referencias)} frases | {1000 * segundos / len(referencias):.1f} ms/frase"
    )
    print(sacrebleu.corpus_bleu(predicciones, [referencias]))
    print(sacrebleu.corpus_chrf(predicciones, [referencias]))


if __name__ == "__main__":
    opciones = argparse.ArgumentParser()
    opciones.add_argument("pesos", type=Path)
    opciones.add_argument("--dispositivo", choices=["cpu", "cuda"], default="cpu")
    opciones.add_argument("--archivo", type=Path)
    opciones.add_argument("--direccion", choices=list(DIRECCIONES), default="en-es")
    opciones.add_argument("--corpus", choices=["libros", "tatoeba"], default="libros")
    modo = opciones.add_mutually_exclusive_group(required=True)
    modo.add_argument("--texto")
    modo.add_argument("--flujo", action="store_true")
    modo.add_argument("--evaluar", type=int)
    argumentos = opciones.parse_args()
    componentes = cargar(argumentos.pesos, argumentos.dispositivo)
    if argumentos.flujo:
        flujo(*componentes, sys.stdin, argumentos.direccion)
    elif argumentos.texto:
        print(traducir(*componentes, argumentos.texto, argumentos.direccion))
    elif argumentos.evaluar and argumentos.evaluar > 0:
        evaluar(
            *componentes, argumentos.evaluar, argumentos.archivo, argumentos.direccion, argumentos.corpus
        )
    else:
        opciones.error("Proporciona un texto o un número positivo de ejemplos.")
