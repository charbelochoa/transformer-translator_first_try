import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch

from config import Configuracion
from dataset import (
    DESCONOCIDO,
    FIN,
    INICIO,
    RELLENO,
    lotes,
    preparar,
    separar,
    tokenizadores,
)
from inference import Sesion, cargar
from model import Traductor
from train import argumentos, calcular, entrenar


class Pruebas(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.origen = torch.tensor([[2, 7, 9, 11, 12, 3, 1]])
        self.destino = torch.tensor([[2, 8, 10, 13, 5]])
        self.ingles, self.espanol, _ = tokenizadores("bpe")

    def modelo(self, espera):
        return Traductor(Configuracion(12, 32, 4, 2, 2, 64, espera=espera), 64, 64).eval()

    def test_cobertura(self):
        frase = "¿Zoom, WhatsApp y café en Toluca? 你好"
        for tokenizador in (self.ingles, self.espanol):
            tokens = tokenizador.encode(frase).ids
            self.assertNotIn(DESCONOCIDO, tokens)
            self.assertEqual(tokenizador.decode(tokens), frase)

    def test_particion(self):
        pares = [("Hi", "Hola"), (" HI ", "Buenas")]
        self.assertIn(0, [len(grupo) for grupo in separar(pares)])

    def test_lotes_y_etiquetas(self):
        pares = [("Hi", "Hola"), ("Hi", "x" * 1000)]
        datos = preparar(pares, self.ingles, self.espanol, 16)
        lote = next(lotes(datos, 4))
        self.assertEqual(tuple(lote.shape), (4, 3, 16))
        self.assertTrue((lote[1:, 2] == RELLENO).all())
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
            ejecutar(segunda, "--pasos", "1")
            ejecutar(segunda, "--reanudar")
            continuo = cargar(primera / "mejor.pt", "cpu")[0]
            reanudado = cargar(segunda / "mejor.pt", "cpu")[0]
            torch.testing.assert_close(continuo.state_dict(), reanudado.state_dict(), atol=0, rtol=0)
            with self.assertRaises(ValueError):
                ejecutar(segunda, "--reanudar", "--espera", "3")


if __name__ == "__main__":
    unittest.main()
