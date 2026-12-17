import argparse
import hashlib
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as funciones

from config import configurar
from dataset import RELLENO, leer_pares, lotes, preparar, separar, tokenizadores
from model import Traductor


def argumentos():
    opciones = argparse.ArgumentParser()
    opciones.add_argument("--dispositivo", choices=["tpu", "cpu"], default="tpu")
    opciones.add_argument("--perfil", choices=["moderno", "original", "prueba"], default="moderno")
    opciones.add_argument("--archivo", type=Path)
    opciones.add_argument("--carpeta", type=Path, default=Path("pesos"))
    inicio = opciones.add_mutually_exclusive_group()
    inicio.add_argument("--pesos-main", type=Path)
    inicio.add_argument("--reanudar", action="store_true")
    opciones.add_argument("--lote", type=int, default=32)
    opciones.add_argument("--longitud", type=int, default=128)
    opciones.add_argument("--espera", type=int, default=0)
    opciones.add_argument("--epocas", type=int, default=20)
    opciones.add_argument(
        "--pasos", type=int, default=0, help="Pasos adicionales en esta sesión, 0 sin límite"
    )
    opciones.add_argument("--tasa", type=float, default=0.0005)
    opciones.add_argument("--calentamiento", type=int, default=1000)
    opciones.add_argument("--semilla", type=int, default=42)
    opciones.add_argument("--informar", type=int, default=50)
    opciones.add_argument("--guardar", type=int, default=500)
    opciones.add_argument("--sin-compilar", action="store_true")
    opciones.add_argument("--fp32", action="store_true")
    parametros = opciones.parse_args()
    if (
        min(
            parametros.lote,
            parametros.epocas,
            parametros.informar,
            parametros.guardar,
            parametros.calentamiento,
            parametros.tasa,
        )
        <= 0
        or parametros.pasos < 0
    ):
        opciones.error("Revisa los tamaños, intervalos y tasa de aprendizaje.")
    if parametros.pesos_main and parametros.perfil != "original":
        opciones.error("--pesos-main requiere --perfil original.")
    return parametros


def elegir_dispositivo(nombre):
    if nombre == "tpu":
        if not hasattr(torch, "tpu") or not torch.tpu.is_available():
            raise RuntimeError("No se detectó una TPU. Verifica TorchTPU y el entorno v5e-1.")
        if torch.tpu.device_count() != 1:
            raise RuntimeError("Selecciona una TPU v5e-1 de un solo chip.")
        propiedades = torch.tpu.get_device_properties(0)
        print(
            f"{propiedades.name} | HBM total: {propiedades.hbm_bytes_per_device / 2**30:.1f} GiB",
            flush=True,
        )
    return torch.device(nombre)


def informar_memoria():
    try:
        from libtpu.sdk import tpumonitoring

        memoria = tpumonitoring.get_metric("hbm_util")
        print(f"HBM | {memoria.description()} | {memoria.data()}", flush=True)
    except (ImportError, RuntimeError, AttributeError, ValueError, OSError) as error:
        print(f"Sin métrica de memoria: {error}", flush=True)


def tasa_actual(paso, maxima, calentamiento):
    return maxima * min(paso / calentamiento, math.sqrt(calentamiento / paso))


def calcular(modelo, lote, mixto):
    origen, destino, etiquetas = lote.unbind(1)
    with torch.autocast(lote.device.type, dtype=torch.bfloat16, enabled=mixto):
        puntajes = modelo(origen, destino)
    suma = funciones.cross_entropy(
        puntajes.float().flatten(0, 1),
        etiquetas.reshape(-1),
        ignore_index=RELLENO,
        label_smoothing=0.1,
        reduction="sum",
    )
    cantidad = (etiquetas != RELLENO).sum().float()
    return suma, cantidad


def pasos_modelo(modelo, optimizador, mixto, compilar):
    def perdida(lote):
        return calcular(modelo, lote, mixto)

    def actualizar():
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0, foreach=False)
        optimizador.step()

    if compilar:
        perdida = torch.compile(perdida, backend="tpu", dynamic=False)
        actualizar = torch.compile(actualizar, backend="tpu", dynamic=False)
    return perdida, actualizar


@torch.no_grad()
def validar(modelo, calcular_perdida, datos, tamano, dispositivo):
    modelo.eval()
    total = torch.zeros(2, device=dispositivo)
    for lote in lotes(datos, tamano):
        total.add_(
            torch.stack(calcular_perdida(lote.to(dispositivo, non_blocking=dispositivo.type == "tpu")))
        )
    suma, cantidad = total.cpu().tolist()
    modelo.train()
    return suma / cantidad


def en_cpu(valor):
    if torch.is_tensor(valor):
        return valor.detach().cpu()
    if isinstance(valor, dict):
        return {clave: en_cpu(elemento) for clave, elemento in valor.items()}
    if isinstance(valor, list):
        return [en_cpu(elemento) for elemento in valor]
    return valor


def guardar(ruta, estado):
    temporal = ruta.with_suffix(".tmp")
    torch.save(en_cpu(estado), temporal)
    temporal.replace(ruta)


def entrenar(parametros):
    ajustes = configurar(parametros.perfil, parametros.longitud, parametros.espera)
    dispositivo = elegir_dispositivo(parametros.dispositivo)
    tpu = dispositivo.type == "tpu"
    mixto = tpu and not parametros.fp32
    torch.manual_seed(parametros.semilla)
    carpeta = parametros.carpeta
    carpeta.mkdir(parents=True, exist_ok=True)
    ultimo = carpeta / "ultimo.pt"
    mejor = carpeta / "mejor.pt"
    if not parametros.reanudar and (ultimo.exists() or mejor.exists()):
        raise FileExistsError("Usa --reanudar o elige otra --carpeta para evitar sobrescribir pesos.")
    tipo = "original" if ajustes.clasico else "bpe"
    ingles, espanol, huella = tokenizadores(tipo)
    modelo = Traductor(ajustes, ingles.get_vocab_size(), espanol.get_vocab_size())
    if parametros.pesos_main:
        antiguos = torch.load(parametros.pesos_main, map_location="cpu", weights_only=True)
        modelo.cargar_original(antiguos["model_state_dict"])
        del antiguos
    print(
        f"{dispositivo} | {'BF16' if mixto else 'FP32'} | {sum(p.numel() for p in modelo.parameters()):,} parámetros",
        flush=True,
    )
    pares = leer_pares(parametros.archivo)
    firma = {
        "ajustes": asdict(ajustes),
        "vocabulario": huella,
        "lote": parametros.lote,
        "semilla": parametros.semilla,
        "tasa": parametros.tasa,
        "calentamiento": parametros.calentamiento,
        "datos": hashlib.sha256(repr(pares).encode()).hexdigest(),
    }
    estado = None
    if parametros.reanudar:
        if not ultimo.is_file():
            raise FileNotFoundError(f"No hay un entrenamiento para reanudar en {ultimo}.")
        estado = torch.load(ultimo, map_location="cpu", weights_only=True)
        if estado["firma"] != firma:
            raise ValueError(
                "Los parámetros, los datos o los tokenizadores cambiaron desde el último guardado."
            )
        modelo.load_state_dict(estado["modelo"])
    entrenamiento, validacion = (
        preparar(grupo, ingles, espanol, ajustes.longitud) for grupo in separar(pares)
    )
    del pares
    modelo.to(dispositivo)
    tasa = torch.zeros((), device=dispositivo)
    optimizador = torch.optim.AdamW(
        modelo.parameters(),
        lr=tasa,
        betas=(0.9, 0.98),
        weight_decay=0.01,
        capturable=tpu,
        foreach=False,
    )
    paso = epoca = desde = 0
    minimo = math.inf
    if estado is not None:
        estado["optimizador"]["param_groups"][0]["capturable"] = tpu
        optimizador.load_state_dict(estado["optimizador"])
        grupo = optimizador.param_groups[0]
        grupo["lr"], grupo["capturable"] = tasa, tpu
        paso, epoca, desde, minimo = (estado[clave] for clave in ("paso", "epoca", "desde", "minimo"))
        torch.set_rng_state(estado["azar"])
        if tpu and estado["azar_tpu"] is not None:
            torch.tpu.set_rng_state(estado["azar_tpu"])
        del estado
    perdida, actualizar = pasos_modelo(modelo, optimizador, mixto, tpu and not parametros.sin_compilar)
    limite = paso + parametros.pasos
    por_epoca = math.ceil(len(entrenamiento) / parametros.lote)
    print(f"Inicio en paso {paso} | {por_epoca} lotes por época", flush=True)
    while epoca < parametros.epocas:
        inicio = time.perf_counter()
        totales = torch.zeros(2, device=dispositivo)
        for lote in lotes(entrenamiento, parametros.lote, parametros.semilla + epoca, desde):
            valor = tasa_actual(paso + 1, parametros.tasa, parametros.calentamiento)
            tasa.copy_(torch.tensor(valor), non_blocking=tpu)
            optimizador.zero_grad(set_to_none=True)
            suma, cantidad = perdida(lote.to(dispositivo, non_blocking=dispositivo.type == "tpu"))
            (suma / cantidad).backward()
            actualizar()
            totales.add_(torch.stack((suma.detach(), cantidad)))
            paso += 1
            desde += 1
            terminar = parametros.pasos > 0 and paso == limite
            fin_epoca = desde == por_epoca
            guardar_ahora = paso % parametros.guardar == 0 or terminar or fin_epoca
            if paso == 1 or paso % parametros.informar == 0 or guardar_ahora:
                acumulada, tokens = totales.cpu().tolist()
                duracion = time.perf_counter() - inicio
                if not math.isfinite(acumulada):
                    raise FloatingPointError("Pérdida no finita. Se conserva el último guardado válido.")
                print(
                    f"Época {epoca + 1} | paso {paso} | pérdida {acumulada / tokens:.4f} | "
                    f"tasa {valor:.2e} | {tokens / duracion:.0f} tokens destino/s",
                    flush=True,
                )
                if tpu and (paso == 1 or guardar_ahora):
                    informar_memoria()
                totales.zero_()
                inicio = time.perf_counter()
            if fin_epoca:
                resultado = validar(modelo, perdida, validacion, parametros.lote, dispositivo)
                if not math.isfinite(resultado):
                    raise FloatingPointError("Pérdida de validación no finita.")
                print(f"Validación: {resultado:.4f}", flush=True)
                epoca += 1
                desde = 0
                if resultado < minimo:
                    minimo = resultado
                    guardar(mejor, {"modelo": modelo.state_dict(), "firma": firma, "paso": paso})
            if guardar_ahora:
                guardar(
                    ultimo,
                    {
                        "firma": firma,
                        "modelo": modelo.state_dict(),
                        "optimizador": optimizador.state_dict(),
                        "epoca": epoca,
                        "paso": paso,
                        "desde": desde,
                        "minimo": minimo,
                        "azar": torch.get_rng_state(),
                        "azar_tpu": torch.tpu.get_rng_state() if tpu else None,
                    },
                )
                print(f"Guardado en {ultimo}", flush=True)
                inicio = time.perf_counter()
            if terminar:
                return


if __name__ == "__main__":
    entrenar(argumentos())
