import argparse
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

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
    bloques = []
    for origen, destino in codificar(pares, ingles, espanol):
        if bilingue:
            if max(len(origen), len(destino)) + 2 <= longitud:
                bloques.append((origen, destino))
        elif len(origen) + 2 <= longitud and len(destino) + 1 <= longitud:
            bloques.append((origen, destino))
    if not bloques:
        raise ValueError("No hay pares para esta longitud y partición.")
    cantidad = len(bloques)
    print(f"Pares conservados: {cantidad:,}/{len(pares):,}", flush=True)
    filas = cantidad * (2 if bilingue else 1)
    datos = torch.full((filas, 3, longitud), RELLENO, dtype=torch.long)

    def escribir(indice, marca, entrada, salida):
        fila = datos[indice]
        fila[0, 0] = marca
        fila[0, 1 : 1 + entrada.numel()] = entrada
        fila[0, 1 + entrada.numel()] = FIN
        fila[1, 0] = INICIO
        fila[1, 1 : 1 + salida.numel()] = salida
        fila[2, : salida.numel()] = salida
        fila[2, salida.numel()] = FIN

    for indice, (origen, destino) in enumerate(bloques):
        entrada, salida = torch.tensor(origen), torch.tensor(destino)
        escribir(indice, HACIA_ES if bilingue else INICIO, entrada, salida)
        if bilingue:
            escribir(indice + cantidad, HACIA_EN, salida, entrada)
    return datos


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
        yield lote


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
