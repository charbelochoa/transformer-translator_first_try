import argparse
import hashlib
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
from pyarrow import parquet
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

RAIZ = Path(__file__).resolve().parent
REVISION = "1f9f6191d0e91a3c539c2595e2fe48fc1420de9b"
URL = f"https://huggingface.co/datasets/Helsinki-NLP/opus_books/resolve/{REVISION}/en-es/train-00000-of-00001.parquet"
HUELLA = "dfc81385b54e4d1a2f10d32ee1f820f036e90ecf75a188c22e90bf8f08af7a11"
ESPECIALES = ["[UNK]", "[PAD]", "[SOS]", "[EOS]"]
DESCONOCIDO, RELLENO, INICIO, FIN = range(4)
IDIOMAS = ["<2es>", "<2en>"]
HACIA_ES, HACIA_EN = 4, 5
DIRECCIONES = {"en-es": HACIA_ES, "es-en": HACIA_EN}


def leer_pares(archivo=None):
    if archivo is None:
        archivo = RAIZ / "datos" / "libros.parquet"
        if not archivo.exists():
            archivo.parent.mkdir(exist_ok=True)
            temporal = archivo.with_suffix(".tmp")
            urlretrieve(URL, temporal)
            if hashlib.sha256(temporal.read_bytes()).hexdigest() != HUELLA:
                raise ValueError("La descarga de OPUS Books está incompleta o cambió.")
            temporal.replace(archivo)
        elif hashlib.sha256(archivo.read_bytes()).hexdigest() != HUELLA:
            raise ValueError(f"OPUS Books dañado. Revisa {archivo}.")
    filas = parquet.read_table(archivo, columns=["translation"])["translation"].to_pylist()
    return [(fila["en"], fila["es"]) for fila in filas if fila["en"].strip() and fila["es"].strip()]


def separar(pares):
    grupos = {}

    def raiz(frase):
        grupos.setdefault(frase, frase)
        while grupos[frase] != frase:
            grupos[frase] = grupos[grupos[frase]]
            frase = grupos[frase]
        return frase

    claves = []
    for par in pares:
        ingles, espanol = (" ".join(texto.casefold().split()) for texto in par)
        clave = "en:" + ingles
        izquierda, derecha = raiz(clave), raiz("es:" + espanol)
        grupos[max(izquierda, derecha)] = min(izquierda, derecha)
        claves.append(clave)
    entrenamiento, validacion = [], []
    for par, clave in zip(pares, claves):
        texto = raiz(clave).removeprefix("en:").encode()
        grupo = int.from_bytes(hashlib.sha256(texto).digest()[:4], "big") % 10
        (validacion if grupo == 0 else entrenamiento).append(par)
    return entrenamiento, validacion


FUENTES = {
    "Tatoeba": ("v2023-04-12", "a26e7675cae64c93ce45e6cae48f38424bf26e0923cec9d7881b1fa2bb636227"),
    "Europarl": ("v8", "cd251d77053242e187625e2b5a42c7a6a917e3f1f9c6d40324d7f77404e3d024"),
}


def fuente(nombre):
    version, huella = FUENTES[nombre]
    ruta = RAIZ / "datos" / f"{nombre}.zip"
    ruta.parent.mkdir(exist_ok=True)
    temporal = ruta.with_suffix(".part")
    archivo = ruta if ruta.exists() else temporal
    if archivo == temporal:
        print(f"Descargando {nombre} {version}", flush=True)
        urlretrieve(f"https://object.pouta.csc.fi/OPUS-{nombre}/{version}/moses/en-es.txt.zip", temporal)
    with archivo.open("rb") as flujo:
        if hashlib.file_digest(flujo, "sha256").hexdigest() != huella:
            raise ValueError(f"Revisa la integridad de {archivo}")
    if archivo == temporal:
        temporal.replace(ruta)
    with (
        zipfile.ZipFile(ruta) as datos,
        datos.open(f"{nombre}.en-es.en") as ingles,
        datos.open(f"{nombre}.en-es.es") as espanol,
    ):
        for indice, (a, b) in enumerate(zip(ingles, espanol, strict=True)):
            if nombre == "Europarl" and indice % 5 != 0:
                continue
            a, b = (" ".join(linea.decode("utf-8").split()) for linea in (a, b))
            if (
                not a
                or not b
                or max(len(a), len(b)) > 600
                or max(len(a), len(b)) > 3 * min(len(a), len(b)) + 8
            ):
                continue
            if a.casefold() == b.casefold() or not all(any(map(str.isalpha, texto)) for texto in (a, b)):
                continue
            yield a, b


def claves(par):
    return tuple(" ".join(texto.casefold().split()) for texto in par)


def ampliar(libros, solo_conversacion=False):
    entrenamiento, validacion = separar(libros)
    conocidos = [set(), set()]
    for par in libros:
        for conjunto, clave in zip(conocidos, claves(par)):
            conjunto.add(clave)
    conversacion = []
    protegidos = [set(), set()]
    for par in fuente("Tatoeba"):
        a, b = claves(par)
        if a in conocidos[0] or b in conocidos[1] or a in protegidos[0] or b in protegidos[1]:
            continue
        if hashlib.sha256(a.encode()).digest()[0] < 6:
            conversacion.append(par)
            protegidos[0].add(a)
            protegidos[1].add(b)
            if len(conversacion) == 3000:
                break
    if solo_conversacion:
        return conversacion
    for par in validacion:
        for conjunto, clave in zip(protegidos, claves(par)):
            conjunto.add(clave)
    vistos = set(map(claves, entrenamiento))
    for nombre in FUENTES:
        inicio = len(entrenamiento)
        for par in fuente(nombre):
            a, b = claves(par)
            if a in protegidos[0] or b in protegidos[1] or (a, b) in vistos:
                continue
            vistos.add((a, b))
            entrenamiento.append(par)
        print(f"{nombre}: {len(entrenamiento) - inicio:,} pares adicionales", flush=True)
    return entrenamiento, validacion + conversacion


def crear_bpe(pares, ruta):
    tokenizador = Tokenizer(models.BPE(unk_token=ESPECIALES[0]))
    tokenizador.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizador.decoder = decoders.ByteLevel()
    entrenador = trainers.BpeTrainer(
        vocab_size=16384,
        min_frequency=2,
        special_tokens=ESPECIALES + IDIOMAS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizador.train_from_iterator(
        (texto for par in pares for texto in par), trainer=entrenador, length=len(pares) * 2
    )
    tokenizador.save(str(ruta), pretty=False)


def tokenizadores(tipo):
    if tipo == "bpe":
        archivos = [RAIZ / "bpe.json"] * 2
    else:
        archivos = [RAIZ / f"tokenizer_{idioma}.json" for idioma in ("en", "es")]
    resultado = []
    for archivo in archivos:
        tokenizador = Tokenizer.from_file(str(archivo))
        especiales = ESPECIALES + IDIOMAS if tipo == "bpe" else ESPECIALES
        if [tokenizador.token_to_id(texto) for texto in especiales] != list(range(len(especiales))):
            raise ValueError(f"Actualiza {archivo.name} y los scripts juntos desde la rama TPU.")
        resultado.append(tokenizador)
    huella = hashlib.sha256(b"".join(ruta.read_bytes() for ruta in archivos)).hexdigest()
    return *resultado, huella


def codificar(pares, ingles, espanol):
    for inicio in range(0, len(pares), 1024):
        origenes, destinos = zip(*pares[inicio : inicio + 1024])
        entradas = ingles.encode_batch(list(origenes))
        salidas = espanol.encode_batch(list(destinos))
        for entrada, salida in zip(entradas, salidas):
            yield entrada.ids, salida.ids


def preparar(pares, ingles, espanol, longitud, bilingue=True):
    multiplicador = 2 if bilingue else 1
    datos = np.full((multiplicador, len(pares), 3, longitud), RELLENO, dtype=np.int32)
    cantidad = 0

    def escribir(fila, marca, entrada, salida):
        fila[0, 0] = marca
        fila[0, 1 : 1 + len(entrada)] = entrada
        fila[0, 1 + len(entrada)] = FIN
        fila[1, 0] = INICIO
        fila[1, 1 : 1 + len(salida)] = salida
        fila[2, : len(salida)] = salida
        fila[2, len(salida)] = FIN

    for origen, destino in codificar(pares, ingles, espanol):
        if len(origen) + 2 > longitud or len(destino) + multiplicador > longitud:
            continue
        escribir(datos[0, cantidad], HACIA_ES if bilingue else INICIO, origen, destino)
        if bilingue:
            escribir(datos[1, cantidad], HACIA_EN, destino, origen)
        cantidad += 1
    if not cantidad:
        raise ValueError("No hay pares para esta longitud y partición.")
    print(f"Pares conservados: {cantidad:,}/{len(pares):,}", flush=True)
    return torch.from_numpy(datos[:, :cantidad].reshape(-1, 3, longitud))


def lotes(datos, tamano, semilla=None, desde=0):
    if semilla is None:
        orden = torch.arange(len(datos))
    else:
        orden = torch.randperm(len(datos), generator=torch.Generator().manual_seed(semilla))
    longitudes = None
    if datos.size(2) == 128:
        largas = (datos[:, :, 64:] != RELLENO).any(dim=(1, 2))
        es_larga = largas[orden]
        orden = torch.cat((orden[~es_larga], orden[es_larga]))
        longitudes = largas
    bloques = orden.split(tamano)
    recorrido = range(len(bloques))
    if semilla is not None and longitudes is not None:
        generador = torch.Generator().manual_seed(semilla + 1)
        recorrido = torch.randperm(len(bloques), generator=generador).tolist()
    for indice in recorrido[desde:]:
        indices = bloques[indice]
        corto = longitudes is not None and not longitudes[indices].any()
        ancho = 64 if corto else datos.size(2)
        lote = datos[:, :, :ancho].index_select(0, indices)
        if len(lote) < tamano:
            extra = lote[:1].expand(tamano - len(lote), -1, -1).clone()
            extra[:, 2].fill_(RELLENO)
            lote = torch.cat((lote, extra))
        yield lote.long()


def medir(pares, tipo):
    ingles, espanol, _ = tokenizadores(tipo)
    conteos = list(codificar(pares, ingles, espanol))
    for idioma, frases in zip(("EN", "ES"), zip(*conteos)):
        total = sum(map(len, frases))
        faltantes = sum(frase.count(DESCONOCIDO) for frase in frases)
        afectadas = sum(DESCONOCIDO in frase for frase in frases)
        print(
            f"{tipo} {idioma} | {faltantes}/{total} desconocidos | {afectadas}/{len(frases)} frases con [UNK]"
        )
    for longitud in (64, 128, 256):
        dentro = sum(
            len(origen) + 2 <= longitud and len(destino) + (2 if tipo == "bpe" else 1) <= longitud
            for origen, destino in conteos
        )
        print(f"{tipo} | longitud {longitud} | caben {dentro}/{len(pares)}")


if __name__ == "__main__":
    opciones = argparse.ArgumentParser()
    opciones.add_argument("--archivo", type=Path)
    opciones.add_argument("--crear-bpe", type=Path)
    argumentos = opciones.parse_args()
    pares = leer_pares(argumentos.archivo)
    entrenamiento, validacion = separar(pares)
    print(f"Entrenamiento: {len(entrenamiento)} | Validación: {len(validacion)}")
    if argumentos.crear_bpe:
        crear_bpe(entrenamiento, argumentos.crear_bpe)
    for tipo in ("original", "bpe"):
        medir(pares, tipo)
