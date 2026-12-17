import math

import torch
from torch import nn
from torch.nn import functional as funciones

from dataset import RELLENO


class Normalizacion(nn.Module):
    def __init__(self, ajustes):
        super().__init__()
        self.clasica = ajustes.clasico
        self.escala = nn.Parameter(torch.ones(1 if self.clasica else ajustes.dimension))
        if self.clasica:
            self.sesgo = nn.Parameter(torch.zeros(1))

    def forward(self, entrada):
        valores = entrada.float()
        if self.clasica:
            centrados = valores - valores.mean(-1, keepdim=True)
            return self.escala * centrados / (valores.std(-1, keepdim=True) + 1e-6) + self.sesgo
        return self.escala * valores * torch.rsqrt(valores.square().mean(-1, keepdim=True) + 1e-6)


class Atencion(nn.Module):
    def __init__(self, ajustes):
        super().__init__()
        self.cabezas = ajustes.cabezas
        self.ancho = ajustes.dimension // ajustes.cabezas
        self.consulta, self.clave, self.valor, self.salida = (
            nn.Linear(ajustes.dimension, ajustes.dimension, bias=ajustes.clasico) for _ in range(4)
        )
        self.abandono = nn.Dropout(ajustes.abandono)

    def dividir(self, matriz):
        return matriz.view(*matriz.shape[:2], self.cabezas, self.ancho).transpose(1, 2)

    def proyectar(self, memoria):
        return self.dividir(self.clave(memoria)), self.dividir(self.valor(memoria))

    def forward(self, entrada, memoria, mascara=None, cache=None, cruzada=False):
        consulta = self.dividir(self.consulta(entrada))
        if cache is not None and cruzada and self in cache:
            clave, valor = cache[self]
        else:
            clave, valor = self.proyectar(memoria)
            if cache is not None:
                if self in cache:
                    anteriores, valores = cache[self]
                    clave = torch.cat((anteriores, clave), dim=2)
                    valor = torch.cat((valores, valor), dim=2)
                cache[self] = clave, valor
        puntajes = (consulta @ clave.transpose(-2, -1)) / math.sqrt(self.ancho)
        if mascara is not None:
            puntajes = puntajes.masked_fill(~mascara, torch.finfo(puntajes.dtype).min)
        pesos = self.abandono(puntajes.float().softmax(-1).to(valor.dtype))
        mezcla = (pesos @ valor).transpose(1, 2).reshape(entrada.shape)
        return self.salida(mezcla)


class Bloque(nn.Module):
    def __init__(self, ajustes, decodificador):
        super().__init__()
        self.atencion = Atencion(ajustes)
        self.norma_atencion = Normalizacion(ajustes)
        self.norma_red = Normalizacion(ajustes)
        self.abandono = nn.Dropout(ajustes.abandono)
        self.clasico = ajustes.clasico
        self.entrada = nn.Linear(ajustes.dimension, ajustes.interior, bias=self.clasico)
        self.salida = nn.Linear(ajustes.interior, ajustes.dimension, bias=self.clasico)
        if not self.clasico:
            self.puerta = nn.Linear(ajustes.dimension, ajustes.interior, bias=False)
        if decodificador:
            self.cruzada = Atencion(ajustes)
            self.norma_cruzada = Normalizacion(ajustes)

    def forward(self, entrada, mascara, memoria=None, visible=None, cache=None):
        normal = self.norma_atencion(entrada)
        entrada = entrada + self.abandono(self.atencion(normal, normal, mascara, cache))
        if memoria is not None:
            consulta = self.norma_cruzada(entrada)
            entrada = entrada + self.abandono(self.cruzada(consulta, memoria, visible, cache, True))
        normal = self.norma_red(entrada)
        oculto = self.entrada(normal)
        if self.clasico:
            oculto = funciones.relu(oculto)
        else:
            oculto = oculto * funciones.silu(self.puerta(normal))
        return entrada + self.abandono(self.salida(self.abandono(oculto)))


class Traductor(nn.Module):
    def __init__(self, ajustes, vocabulario_origen, vocabulario_destino):
        super().__init__()
        self.ajustes = ajustes
        dimension = ajustes.dimension
        self.origen = nn.Embedding(vocabulario_origen, dimension)
        if ajustes.clasico:
            self.destino = nn.Embedding(vocabulario_destino, dimension)
            self.proyeccion = nn.Linear(dimension, vocabulario_destino)
        elif vocabulario_origen != vocabulario_destino:
            raise ValueError("El modelo moderno requiere un vocabulario compartido.")
        self.codificador = nn.ModuleList(Bloque(ajustes, False) for _ in range(ajustes.capas_origen))
        self.decodificador = nn.ModuleList(Bloque(ajustes, True) for _ in range(ajustes.capas_destino))
        self.norma_origen = Normalizacion(ajustes)
        self.norma_destino = Normalizacion(ajustes)
        self.abandono = nn.Dropout(ajustes.abandono)
        indices = torch.arange(ajustes.longitud)
        frecuencias = torch.exp(torch.arange(0, dimension, 2).float() * (-math.log(10000.0) / dimension))
        angulos = indices[:, None] * frecuencias
        posiciones = torch.stack((angulos.sin(), angulos.cos()), dim=-1).flatten(1)
        self.register_buffer("posiciones", posiciones, persistent=False)
        self.register_buffer("causal", indices[None, :] <= indices[:, None], persistent=False)
        self.register_buffer(
            "lectura", indices[None, :] <= indices[:, None] + ajustes.espera, persistent=False
        )
        for parametro in self.parameters():
            if parametro.ndim > 1:
                nn.init.xavier_uniform_(parametro)
        if not ajustes.clasico:
            nn.init.normal_(self.origen.weight, std=dimension**-0.5)

    def situar(self, vectores, inicio=0):
        posiciones = self.posiciones[inicio : inicio + vectores.size(1)]
        return self.abandono(vectores * math.sqrt(self.ajustes.dimension) + posiciones)

    def codificar(self, origen):
        largo = origen.size(1)
        visibles = origen[:, None, None, :] != RELLENO
        mascara = visibles
        if self.ajustes.espera:
            mascara = visibles & self.causal[:largo, :largo]
        estado = self.situar(self.origen(origen))
        for bloque in self.codificador:
            estado = bloque(estado, mascara)
        return self.norma_origen(estado), visibles

    def decodificar(self, destino, memoria, visibles, paso=0, cache=None):
        largo = destino.size(1)
        mascara = None
        if cache is None:
            mascara = self.causal[:largo, :largo] & (destino[:, None, None, :] != RELLENO)
        if self.ajustes.espera:
            visibles = visibles & self.lectura[paso : paso + largo, : memoria.size(1)]
        tabla = self.destino if self.ajustes.clasico else self.origen
        estado = self.situar(tabla(destino), paso)
        for bloque in self.decodificador:
            estado = bloque(estado, mascara, memoria, visibles, cache)
        estado = self.norma_destino(estado)
        if self.ajustes.clasico:
            return self.proyeccion(estado)
        return funciones.linear(estado, self.origen.weight)

    def leer_token(self, token, posicion, cache):
        if not self.ajustes.espera:
            raise ValueError("La lectura incremental requiere entrenamiento con espera.")
        estado = self.situar(self.origen(token), posicion)
        for bloque in self.codificador:
            estado = bloque(estado, None, cache=cache)
        memoria = self.norma_origen(estado)
        for bloque in self.decodificador:
            atencion = bloque.cruzada
            clave, valor = atencion.proyectar(memoria)
            if atencion in cache:
                anteriores, valores = cache[atencion]
                clave = torch.cat((anteriores, clave), dim=2)
                valor = torch.cat((valores, valor), dim=2)
            cache[atencion] = clave, valor
        return memoria

    def forward(self, origen, destino):
        memoria, visibles = self.codificar(origen)
        return self.decodificar(destino, memoria, visibles)

    def cargar_original(self, pesos):
        if not self.ajustes.clasico:
            raise ValueError("Los pesos de main requieren --perfil original.")
        nombres = {
            "src_embed.embedding": "origen",
            "tgt_embed.embedding": "destino",
            "projection_layer.proj": "proyeccion",
            "encoder.norm": "norma_origen",
            "decoder.norm": "norma_destino",
            "encoder.layers": "codificador",
            "decoder.layers": "decodificador",
            "self_attention_block": "atencion",
            "cross_attention_block": "cruzada",
            "feed_forward_block.linear_1": "entrada",
            "feed_forward_block.linear_2": "salida",
            "residual_connections.0.norm": "norma_atencion",
            "residual_connections.1.norm": "norma_red",
            "residual_conections.0.norm": "norma_atencion",
            "residual_conections.1.norm": "norma_cruzada",
            "residual_conections.2.norm": "norma_red",
            "w_q": "consulta",
            "w_k": "clave",
            "w_v": "valor",
            "w_o": "salida",
            ".alpha": ".escala",
        }
        convertidos = {}
        for nombre, valor in pesos.items():
            if nombre in ("src_pos.pe", "tgt_pos.pe"):
                continue
            for anterior, nuevo in nombres.items():
                nombre = nombre.replace(anterior, nuevo)
            if "norma_" in nombre:
                nombre = nombre.replace(".bias", ".sesgo")
            convertidos[nombre] = valor
        self.load_state_dict(convertidos)
