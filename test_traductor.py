import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch

from config import Configuracion
from dataset import (
    DESCONOCIDO,
    FIN,
    HACIA_EN,
    HACIA_ES,
    INICIO,
    RELLENO,
    lotes,
    preparar,
    separar,
    tokenizadores,
)
from inference import Sesion, cargar
from model import Traductor
from train import (
    argumentos,
    calcular,
    elegir_dispositivo,
    entrenar,
    guardar,
    obtener_azar_tpu,
    recuperar,
    restaurar_azar_tpu,
)


class PruebasDispositivo(unittest.TestCase):
    def test_detectar_tpu(self):
        dispositivo = SimpleNamespace(type="tpu")
        modulo = Mock(spec=["get_device_properties"])
        modulo.get_device_properties.side_effect = RuntimeError("Sin datos de memoria")
        with (
            patch.object(torch, "tpu", modulo, create=True),
            patch.object(torch.accelerator, "current_accelerator", return_value=dispositivo) as detectar,
            patch.object(torch.accelerator, "device_count", return_value=1),
        ):
            self.assertIs(elegir_dispositivo("tpu"), dispositivo)
            detectar.assert_called_once_with(check_available=True)

    def test_evitar_otro_dispositivo(self):
        for dispositivo in (None, torch.device("cuda"), torch.device("cpu")):
            with (
                patch.object(torch.accelerator, "current_accelerator", return_value=dispositivo),
                self.assertRaisesRegex(RuntimeError, "No se detectó"),
            ):
                elegir_dispositivo("tpu")
        with (
            patch.object(
                torch.accelerator, "current_accelerator", return_value=SimpleNamespace(type="tpu")
            ),
            patch.object(torch.accelerator, "device_count", return_value=4),
            self.assertRaisesRegex(RuntimeError, "un solo chip"),
        ):
            elegir_dispositivo("tpu")

    def test_azar_tpu(self):
        azar = torch.get_rng_state()
        aleatorio = Mock(spec=["get_rng_state"])
        aleatorio.get_rng_state.return_value = azar
        modulo = Mock(spec=["set_rng_state"])
        with (
            patch.object(torch.accelerator, "random", aleatorio, create=True),
            patch.object(torch, "tpu", modulo, create=True),
        ):
            restaurar_azar_tpu(obtener_azar_tpu())
            modulo.set_rng_state.assert_called_once_with(azar)
            aleatorio.get_rng_state.side_effect = RuntimeError("Generador no disponible")
            self.assertIsNone(obtener_azar_tpu())


class Pruebas(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.origen = torch.tensor([[HACIA_ES, 7, 9, 11, 12, 3, 1]])
        self.destino = torch.tensor([[2, 8, 10, 13, 5]])
        self.ingles, self.espanol, _ = tokenizadores("bpe")

    def modelo(self, espera):
        return Traductor(Configuracion(12, 32, 4, 2, 2, 64, espera=espera), 64, 64).eval()

    def test_v2(self):
        from config import configurar
        from train import ubicaciones

        with patch("sys.argv", ["train.py", "--perfil", "v2", "--sin-respaldo"]):
            opciones = argumentos()
        self.assertEqual((opciones.lote, opciones.guardar, opciones.epocas), (64, 5000, 20))
        ajustes = configurar(opciones.perfil, opciones.longitud, opciones.espera)
        self.assertEqual((ajustes.dimension, ajustes.capas_origen, ajustes.capas_destino), (512, 6, 4))
        with patch.object(Path, "mkdir"):
            self.assertEqual(ubicaciones(opciones)[0].name, "pesos_v2")

    def test_ampliacion(self):
        import hashlib

        from dataset import ampliar

        frase = next(
            f"frase {i}" for i in range(5000) if hashlib.sha256(f"frase {i}".encode()).digest()[0] < 6
        )
        ejemplos = [(frase, "reserva"), ("otro", "reserva"), (frase, "otra"), ("normal", "corriente")]
        with patch("dataset.fuente", return_value=ejemplos):
            entrenamiento, validacion = ampliar([("book", "libro")])
        self.assertIn((frase, "reserva"), validacion)
        for indice in (0, 1):
            self.assertFalse({par[indice] for par in entrenamiento} & {par[indice] for par in validacion})
        self.assertEqual(len(entrenamiento), len(set(entrenamiento)))

    def test_cobertura(self):
        frase = "¿Zoom, WhatsApp y café en Toluca? 你好"
        for tokenizador in (self.ingles, self.espanol):
            tokens = tokenizador.encode(frase).ids
            self.assertNotIn(DESCONOCIDO, tokens)
            self.assertEqual(tokenizador.decode(tokens), frase)

    def test_particion(self):
        pares = [("Hi", "Hola"), (" HI ", "Buenas")]
        self.assertIn(0, [len(grupo) for grupo in separar(pares)])

    def test_particion_bilingue(self):
        pares = [("Hi", "¡Hola!"), ("Hello", " ¡HOLA! "), ("HELLO", "Buenas")]
        self.assertIn(0, [len(grupo) for grupo in separar(pares)])

    def test_direcciones(self):
        for direccion, marca in (("es-en", HACIA_EN), ("en-es", HACIA_ES)):
            modelo = self.modelo(2)
            sesion = Sesion(modelo, direccion)
            sesion.recibir([9])
            memoria, _ = modelo.codificar(torch.tensor([[marca, 9]]))
            torch.testing.assert_close(sesion.memoria, memoria)
        with self.assertRaises(ValueError):
            Sesion(self.modelo(2), "es-fr")

    def test_longitudes(self):
        datos = torch.full((23, 3, 128), RELLENO)
        datos[:, 0, 0] = torch.arange(23) + 10
        datos[:, 2, 0] = FIN
        datos[10:, 0, 80] = FIN
        completos = list(lotes(datos, 4, semilla=23))
        self.assertEqual({lote.size(-1) for lote in completos}, {64, 128})
        indices = []
        for lote in completos:
            for fila in lote:
                if fila[2, 0] == FIN:
                    indice = int(fila[0, 0]) - 10
                    indices.append(indice)
                    if indice >= 10:
                        self.assertEqual(fila[0, 80], FIN)
        self.assertEqual(sorted(indices), list(range(23)))
        torch.testing.assert_close(completos[2:], list(lotes(datos, 4, semilla=23, desde=2)))

    def test_respaldo(self):
        with tempfile.TemporaryDirectory() as ruta:
            local = Path(ruta) / "ultimo.pt"
            respaldo = Path(ruta) / "drive"
            guardar(local, {"firma": {}, "paso": 15}, respaldo)
            local.write_bytes(b"incompleto")
            estado = recuperar(local.parent, respaldo, local.name, {})
            self.assertEqual(estado["paso"], 15)
            self.assertEqual(local.read_bytes(), (respaldo / local.name).read_bytes())
            guardar(local, {"firma": {}, "paso": 16}, None)
            self.assertEqual(recuperar(local.parent, respaldo, local.name, {})["paso"], 16)

    def test_lotes_y_etiquetas(self):
        pares = [("Hi", "Hola"), ("Hi", "x" * 1000)]
        datos = preparar(pares, self.ingles, self.espanol, 16)
        lote = next(lotes(datos, 4))
        self.assertEqual(tuple(lote.shape), (4, 3, 16))
        self.assertTrue((lote[2:, 2] == RELLENO).all())
        self.assertEqual(lote[0, 0, 0], HACIA_ES)
        self.assertEqual(lote[1, 0, 0], HACIA_EN)
        for indice in range(2):
            origen = lote[indice, 0, 1:]
            self.assertTrue(torch.equal(origen, lote[1 - indice, 2, :-1]))
        self.assertEqual(lote[0, 1, 0], INICIO)
        objetivo = self.espanol.encode("Hola").ids + [FIN]
        self.assertEqual(lote[0, 2, : len(objetivo)].tolist(), objetivo)

    def test_sin_fuga(self):
        modelo = self.modelo(2)
        prediccion = modelo(self.origen, self.destino)
        origen = self.origen.clone()
        origen[0, 3:5] = 30
        torch.testing.assert_close(prediccion[:, :1], modelo(origen, self.destino)[:, :1])
        destino = self.destino.clone()
        destino[0, 3:] = 40
        torch.testing.assert_close(prediccion[:, :3], modelo(self.origen, destino)[:, :3])
        self.assertFalse(torch.allclose(prediccion[:, -1], modelo(origen, self.destino)[:, -1]))

    @torch.inference_mode()
    def test_cache(self):
        for espera in (0, 2):
            modelo = self.modelo(espera)
            referencia = modelo(self.origen, self.destino)
            sesion = Sesion(modelo)
            if not espera:
                sesion.memoria, sesion.visibles = modelo.codificar(self.origen)
            for paso in range(self.destino.size(1)):
                if espera:
                    while sesion.leidos <= min(5, espera + paso):
                        sesion.leer(int(self.origen[0, sesion.leidos]))
                salida = modelo.decodificar(
                    self.destino[:, paso : paso + 1], sesion.memoria, sesion.visibles, paso, sesion.cache
                )
                torch.testing.assert_close(referencia[:, paso], salida[:, 0], atol=2e-6, rtol=1e-5)

    def test_espera(self):
        sesion = Sesion(self.modelo(3))
        self.assertEqual(sesion.recibir([7, 8]), [])
        sesion.recibir([9])
        self.assertTrue(sesion.terminada or len(sesion.generados) == 1)
        with self.assertRaises(ValueError):
            Sesion(self.modelo(0)).recibir([7])

    def test_precision_mixta(self):
        modelo = self.modelo(2).train()
        lote = torch.randint(4, 64, (4, 3, 12))
        suma, cantidad = calcular(modelo, lote, True)
        (suma / cantidad).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in modelo.parameters()))

    def test_reanudacion(self):
        pares = [(f"Hello {i}", f"Hola {i}") for i in range(20)]

        def ejecutar(carpeta, *extra):
            orden = [
                "train.py",
                "--perfil",
                "prueba",
                "--dispositivo",
                "cpu",
                "--longitud",
                "16",
                "--epocas",
                "1",
                "--espera",
                "2",
                "--lote",
                "8",
                "--carpeta",
                str(carpeta),
                *extra,
            ]
            with patch("sys.argv", orden), patch("train.leer_pares", return_value=pares):
                entrenar(argumentos())

        with tempfile.TemporaryDirectory() as ruta:
            primera = Path(ruta) / "continua"
            segunda = Path(ruta) / "interrumpida"
            ejecutar(primera)
            copia = Path(ruta) / "drive"
            ejecutar(segunda, "--pasos", "1", "--respaldo", str(copia))
            segunda = Path(ruta) / "nueva_sesion"
            ejecutar(segunda, "--respaldo", str(copia))
            with zipfile.ZipFile(copia / "traductor.zip") as paquete:
                self.assertIsNone(paquete.testzip())
                self.assertNotIn("ultimo.pt", paquete.namelist())
                self.assertTrue({"mejor.pt", "inference.py", "bpe.json"}.issubset(paquete.namelist()))
            pesos = torch.load(segunda / "mejor.pt", map_location="cpu", weights_only=True)
            self.assertEqual(set(pesos["validacion"]), {"en-es", "es-en"})
            continuo = cargar(primera / "mejor.pt", "cpu")[0]
            reanudado = cargar(segunda / "mejor.pt", "cpu")[0]
            torch.testing.assert_close(continuo.state_dict(), reanudado.state_dict(), atol=0, rtol=0)
            with self.assertRaises(ValueError):
                ejecutar(segunda, "--reanudar", "--espera", "3")


if __name__ == "__main__":
    unittest.main()
