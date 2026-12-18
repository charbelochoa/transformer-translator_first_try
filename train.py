import argparse
import hashlib
import math
import pickle
import shutil
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as funciones

from config import configurar
from dataset import (
    RELLENO,
    ampliar,
    leer_pares,
    lotes,
    preparar,
    separar,
    tokenizadores,
)
from model import Traductor


def argumentos():
    opciones = argparse.ArgumentParser()
    opciones.add_argument("--dispositivo", choices=["tpu", "cpu"], default="tpu")
    opciones.add_argument("--perfil", choices=["v2", "moderno", "original", "prueba"], default="moderno")
    opciones.add_argument("--archivo", type=Path)
    opciones.add_argument("--carpeta", type=Path)
    copias = opciones.add_mutually_exclusive_group()
    copias.add_argument("--respaldo", type=Path)
    copias.add_argument("--sin-respaldo", action="store_true")
    inicio = opciones.add_mutually_exclusive_group()
    inicio.add_argument("--pesos-main", type=Path)
    inicio.add_argument("--reanudar", action="store_true")
    opciones.add_argument("--lote", type=int)
    opciones.add_argument("--longitud", type=int, default=128)
    opciones.add_argument("--espera", type=int)
    opciones.add_argument("--epocas", type=int, default=20)
    opciones.add_argument(
        "--pasos", type=int, default=0, help="Pasos adicionales en esta sesión, 0 sin límite"
    )
    opciones.add_argument("--tasa", type=float, default=0.0005)
    opciones.add_argument("--calentamiento", type=int, default=1000)
    opciones.add_argument("--semilla", type=int, default=42)
    opciones.add_argument("--informar", type=int, default=50)
    opciones.add_argument("--guardar", type=int)
    opciones.add_argument("--sin-compilar", action="store_true")
    opciones.add_argument("--fp32", action="store_true")
    parametros = opciones.parse_args()
    if parametros.guardar is None:
        parametros.guardar = 5000 if parametros.perfil == "v2" else 500
    if parametros.lote is None:
        parametros.lote = 64 if parametros.perfil == "v2" else 32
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
    if parametros.espera is None:
        parametros.espera = 0 if parametros.perfil == "original" else 5
    return parametros


def elegir_dispositivo(nombre):
    if nombre != "tpu":
        return torch.device(nombre)
    dispositivo = torch.accelerator.current_accelerator(check_available=True)
    if dispositivo is None or dispositivo.type != "tpu":
        raise RuntimeError("No se detectó una TPU. Verifica TorchTPU y el entorno v5e-1.")
    if torch.accelerator.device_count() != 1:
        raise RuntimeError("Selecciona una TPU v5e-1 de un solo chip.")
    try:
        propiedades = torch.tpu.get_device_properties(0)
        print(
            f"{propiedades.name} | HBM total: {propiedades.hbm_bytes_per_device / 2**30:.1f} GiB",
            flush=True,
        )
    except (AttributeError, RuntimeError) as error:
        print(f"TPU detectada. Sin información de memoria: {error}", flush=True)
    return dispositivo


def obtener_azar_tpu():
    try:
        return torch.accelerator.random.get_rng_state()
    except (AttributeError, RuntimeError) as error:
        print(f"Se guardará el avance sin el estado aleatorio de la TPU: {error}", flush=True)
        return None


def restaurar_azar_tpu(azar):
    try:
        restaurar = getattr(torch.accelerator.random, "set_rng_state", None)
        if restaurar is None:
            restaurar = torch.tpu.set_rng_state
        restaurar(azar)
    except (AttributeError, RuntimeError) as error:
        print(f"Se reanuda sin restaurar el estado aleatorio de la TPU: {error}", flush=True)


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


def copiar(origen, destino):
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporal = destino.with_suffix(destino.suffix + ".tmp")
    shutil.copyfile(origen, temporal)
    if temporal.stat().st_size != origen.stat().st_size:
        raise OSError(f"Copia incompleta de {origen.name}")
    temporal.replace(destino)


def respaldar(ruta, respaldo):
    if respaldo is None:
        return
    try:
        copiar(ruta, respaldo / ruta.name)
        print(f"Respaldo en {respaldo / ruta.name}", flush=True)
    except OSError as error:
        print(f"AVISO: falló el respaldo de {ruta.name}. Conserva {ruta}. {error}", flush=True)


def guardar(ruta, estado, respaldo):
    temporal = ruta.with_suffix(".tmp")
    torch.save(en_cpu(estado), temporal)
    temporal.replace(ruta)
    respaldar(ruta, respaldo)


def empaquetar(carpeta, clasico, respaldo):
    archivos = ["config.py", "model.py", "inference.py", "dataset.py"]
    archivos.extend(["tokenizer_en.json", "tokenizer_es.json"] if clasico else ["bpe.json"])
    paquete = carpeta / "traductor.zip"
    temporal = paquete.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporal, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as comprimido:
        comprimido.write(carpeta / "mejor.pt", "mejor.pt")
        for nombre in archivos:
            comprimido.write(Path(__file__).parent / nombre, nombre)
        comprimido.writestr(
            "requirements.txt", "torch>=2.6\ntokenizers==0.22.2\npyarrow>=17\nsacrebleu>=2.4,<3\n"
        )
    temporal.replace(paquete)
    print(f"Descarga para inferencia: {paquete}", flush=True)
    respaldar(paquete, respaldo)


def recuperar(carpeta, respaldo, nombre, firma):
    candidatos = [carpeta / nombre]
    if respaldo is not None:
        candidatos.append(respaldo / nombre)
    elegido = estado = None
    encontrados = False
    for ruta in candidatos:
        if not ruta.is_file():
            continue
        encontrados = True
        try:
            with zipfile.ZipFile(ruta) as archivo:
                if archivo.testzip() is not None:
                    raise zipfile.BadZipFile("Error de integridad")
            actual = torch.load(ruta, map_location="cpu", weights_only=True)
        except (zipfile.BadZipFile, OSError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
            print(f"No se pudo leer {ruta}: {error}", flush=True)
            continue
        if actual.get("firma") != firma:
            raise ValueError(
                f"{ruta} pertenece a otra configuración. Usa una carpeta y respaldo distintos."
            )
        if estado is None or actual["paso"] > estado["paso"]:
            elegido, estado = ruta, actual
    if encontrados and estado is None:
        raise ValueError(f"No hay copia íntegra de {nombre}. Se conservaron los archivos.")
    if elegido is not None and elegido.parent != carpeta:
        copiar(elegido, carpeta / nombre)
        print(f"Recuperado desde {elegido}", flush=True)
    return estado


def ubicaciones(parametros):
    colab = Path("/content")
    local = colab / "pesos" if colab.is_dir() else Path("pesos")
    if parametros.perfil == "v2":
        local = local.with_name("pesos_v2")
    carpeta = (parametros.carpeta or local).resolve()
    carpeta.mkdir(parents=True, exist_ok=True)
    unidad = colab / "drive/MyDrive"
    respaldo = parametros.respaldo
    if not parametros.sin_respaldo and respaldo is None and parametros.carpeta is None and unidad.is_dir():
        directorio = {"v2": "v2_44m", "original": "original"}.get(parametros.perfil, "bilingue_v2")
        respaldo = unidad / "Traductor_TPU" / directorio
    if respaldo is not None:
        respaldo = respaldo.resolve()
        if carpeta == respaldo:
            raise ValueError("Usa una carpeta de respaldo distinta de la local.")
        if respaldo.is_relative_to(colab / "drive") and not unidad.is_dir():
            raise FileNotFoundError("Monta Google Drive antes de usarlo como respaldo.")
        respaldo.mkdir(parents=True, exist_ok=True)
    print(f"Pesos locales en {carpeta}", flush=True)
    if respaldo is not None:
        print(f"Copias de seguridad en {respaldo}", flush=True)
    elif colab.is_dir():
        print(
            "AVISO: sin respaldo. Los archivos locales se pierden al eliminar el entorno de Colab.",
            flush=True,
        )
    return carpeta, respaldo


def entrenar(parametros):
    ajustes = configurar(parametros.perfil, parametros.longitud, parametros.espera)
    dispositivo = elegir_dispositivo(parametros.dispositivo)
    tpu = dispositivo.type == "tpu"
    mixto = tpu and not parametros.fp32
    torch.manual_seed(parametros.semilla)
    carpeta, respaldo = ubicaciones(parametros)
    ultimo = carpeta / "ultimo.pt"
    mejor = carpeta / "mejor.pt"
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
        "direcciones": ["en-es"] if ajustes.clasico else ["en-es", "es-en"],
        "version_datos": 2,
        "vocabulario": huella,
        "lote": parametros.lote,
        "semilla": parametros.semilla,
        "tasa": parametros.tasa,
        "calentamiento": parametros.calentamiento,
        "datos": hashlib.sha256(repr(pares).encode()).hexdigest(),
    }
    if parametros.perfil == "v2" and parametros.archivo is None:
        grupos_datos = ampliar(pares)
        huella_datos = hashlib.sha256()
        for grupo_datos in grupos_datos:
            huella_datos.update(len(grupo_datos).to_bytes(8, "big"))
            for par in grupo_datos:
                huella_datos.update(repr(par).encode())
        firma["datos"] = huella_datos.hexdigest()
        firma["version_datos"] = 3
        del grupo_datos
    else:
        grupos_datos = separar(pares)
    estado = recuperar(carpeta, respaldo, ultimo.name, firma)
    if parametros.reanudar and estado is None:
        raise FileNotFoundError(f"No hay un entrenamiento para reanudar en {ultimo}.")
    if estado is not None and parametros.pesos_main:
        raise FileExistsError(
            "La carpeta ya contiene un entrenamiento. Omite --pesos-main para reanudarlo."
        )
    anterior = recuperar(carpeta, respaldo, mejor.name, firma)
    if estado is None and anterior is not None:
        raise FileExistsError(
            "Hay pesos de inferencia sin optimizador. Recupera ultimo.pt o cambia de carpeta."
        )
    if estado is not None:
        modelo.load_state_dict(estado["modelo"])
        if anterior is not None:
            empaquetar(carpeta, ajustes.clasico, respaldo)
        if estado["epoca"] >= parametros.epocas:
            print(f"Ya se completaron {estado['epoca']} épocas.", flush=True)
            return
    del anterior
    entrenamiento, validacion = (
        preparar(grupo, ingles, espanol, ajustes.longitud, bilingue=not ajustes.clasico)
        for grupo in grupos_datos
    )
    del pares, grupos_datos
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
            restaurar_azar_tpu(estado["azar_tpu"])
        del estado
    perdida, actualizar = pasos_modelo(modelo, optimizador, mixto, tpu and not parametros.sin_compilar)
    limite = paso + parametros.pasos
    por_epoca = math.ceil(len(entrenamiento) / parametros.lote)
    objetivo = parametros.epocas * por_epoca
    print(f"Inicio en paso {paso} | {por_epoca} lotes por época | objetivo {objetivo} pasos", flush=True)
    while epoca < parametros.epocas:
        inicio = time.perf_counter()
        totales = torch.zeros(2, device=dispositivo)
        paso_inicial = paso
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
                velocidad = (paso - paso_inicial) / duracion
                print(
                    f"Época {epoca + 1}/{parametros.epocas} | paso {paso}/{objetivo} | pérdida {acumulada / tokens:.4f} | "
                    f"tasa {valor:.2e} | {tokens / duracion:.0f} tokens destino/s | {velocidad:.2f} pasos/s",
                    flush=True,
                )
                if tpu and (paso == 1 or guardar_ahora):
                    informar_memoria()
                totales.zero_()
                paso_inicial = paso
                inicio = time.perf_counter()
            if fin_epoca:
                grupos = (validacion,) if ajustes.clasico else validacion.chunk(2)
                resultados = {}
                for direccion, grupo in zip(firma["direcciones"], grupos):
                    resultados[direccion] = validar(modelo, perdida, grupo, parametros.lote, dispositivo)
                    print(f"Validación {direccion}: {resultados[direccion]:.4f}", flush=True)
                resultado = sum(resultados.values()) / len(resultados)
                if not math.isfinite(resultado):
                    raise FloatingPointError("Pérdida de validación no finita.")
                print(f"Validación: {resultado:.4f}", flush=True)
                epoca += 1
                desde = 0
                if resultado < minimo:
                    minimo = resultado
                    guardar(
                        mejor,
                        {
                            "modelo": modelo.state_dict(),
                            "firma": firma,
                            "paso": paso,
                            "validacion": resultados,
                        },
                        respaldo,
                    )
                    empaquetar(carpeta, ajustes.clasico, respaldo)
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
                        "azar_tpu": obtener_azar_tpu() if tpu else None,
                    },
                    respaldo,
                )
                print(f"Guardado en {ultimo}", flush=True)
                inicio = time.perf_counter()
            if terminar:
                return


if __name__ == "__main__":
    entrenar(argumentos())
