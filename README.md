# Traductor inglés → español en TPU v5e-1

[**Abrir TPU.ipynb en Colab**](https://colab.research.google.com/github/charbelochoa/transformer-translator_first_try/blob/TPU/TPU.ipynb) · [Código original en main](https://github.com/charbelochoa/transformer-translator_first_try/tree/main) · [Pesos originales en Drive](https://drive.google.com/drive/folders/10OsxWC3kLNTw34Hq1TNlqL5stAh-TK5N?usp=drive_link)

Selecciona **TPU v5e-1** en una sesión nueva de Colab. Ejecuta el cuaderno para instalar el entorno aislado, montar Drive y probar 100 pasos. Cada nueva ejecución de la celda de entrenamiento continúa desde el último guardado de su carpeta. El cuaderno arranca con traducción incremental de texto y una espera de cinco tokens.

La primera ejecución compila los grafos. Compara los intervalos posteriores de tokens de destino por segundo y revisa la métrica HBM. La prueba de 100 pasos sirve para comprobar ejecución, pérdida finita y guardado. Con lote 32, suma 2,491 pasos para completar la primera época y obtener la primera validación. El primer resultado de calidad útil será la comparación entre varias épocas.

## Elegir un modelo

| Perfil | Parámetros | Codificador / decodificador | Vocabulario | Uso |
|---|---:|---:|---|---|
| moderno | 18,094,080 | 4 / 2 | BPE compartido de 16,384 | Entrenar desde cero por frase o por prefijos |
| original | 89,986,928 | 6 / 6 | WordLevel de 29,549 y 30,000 | Importar los pesos de main |
| prueba | 1,147,328 | 1 / 1 | El mismo BPE | Verificar el flujo en CPU |

El perfil moderno conserva la arquitectura de codificador y decodificador implementada a mano. Usa dimensión 384, seis cabezas, RMSNorm antes de cada subcapa, SwiGLU y la misma matriz para las representaciones de ambos idiomas y la salida. El decodificador tiene menos capas para reducir el trabajo que se repite al generar cada token. La calidad y la latencia se deben medir para cada perfil.

## Entrenar por terminal

En Linux con Python 3.12 y una TPU de un chip, instala [TorchTPU](https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu) en un entorno aislado. La distribución de PyTorch con sufijo `+cpu` evita instalar CUDA. TorchTPU registra el dispositivo `tpu`. El entrenador falla explícitamente si el dispositivo pedido no está disponible.

```bash
git clone --branch TPU --single-branch https://github.com/charbelochoa/transformer-translator_first_try.git
cd transformer-translator_first_try
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tpu.txt
python train.py --espera 5 --carpeta pesos/flujo --pasos 100 --informar 25
python train.py --espera 5 --carpeta pesos/flujo --reanudar --pasos 2491
```

Para entrenar por frases completas desde cero, usa otra carpeta.

```bash
python train.py --espera 0 --carpeta pesos/frases --epocas 1
```

Para aprovechar el entrenamiento anterior, indica la ruta local de un archivo de main. La importación carga los parámetros y reinicia AdamW, el conteo y el calendario de aprendizaje. Los JSON originales siguen intactos. La partición original fue aleatoria y puede haber incluido ejemplos de la validación actual.

```bash
python train.py --perfil original --pesos-main weights/tmodel_14.pt --lote 8 --tasa 0.0001 --carpeta pesos/original --pasos 100
python train.py --perfil original --reanudar --lote 8 --tasa 0.0001 --carpeta pesos/original --pasos 500
```

Sustituye `tmodel_14.pt` por el archivo disponible. Con longitud 128 se regeneran las primeras 128 posiciones sinusoidales. Usa `--longitud 350` para conservar el límite de main y reduce el lote si falta memoria.

### Ajustes de entrenamiento

- **Cómputo.** BF16 en operaciones compatibles, pérdida en FP32 y [compilación con TorchTPU](https://torchtpu.readthedocs.io/en/latest/how_torchtpu_works/). Cada par se tokeniza una vez por sesión. Las máscaras se generan en el dispositivo. El último lote mantiene la misma forma y sus filas adicionales tienen todas las etiquetas ignoradas.
- **Optimización.** AdamW, calentamiento lineal de 1,000 pasos hasta 0.0005, descenso inversamente proporcional a la raíz del paso, norma de gradiente máxima 1 y suavizado de etiquetas 0.1. La pérdida se promedia sobre tokens de destino válidos.
- **Guardado.** `ultimo.pt` incluye pesos, optimizador, posición en la época, generadores aleatorios y huellas de datos y vocabulario. Se actualiza cada 500 pasos, al acabar una época y al llegar a `--pasos`. `mejor.pt` guarda el modelo con menor pérdida de validación. Para continuar, conserva carpeta, perfil, espera, longitud, lote, semilla, tasa y calentamiento. `--pasos` cuenta pasos adicionales y `--epocas` fija el máximo total.
- **Diagnóstico.** Si falta memoria, prueba `--lote 16` en otra carpeta. Usa `--sin-compilar` para aislar problemas de compilación y `--fp32` para comprobar la precisión. No extrapoles el tiempo de una A100 a la TPU.

## Datos y tokenizadores

El script descarga [OPUS Books en-es](https://huggingface.co/datasets/Helsinki-NLP/opus_books/tree/1f9f6191d0e91a3c539c2595e2fe48fc1420de9b/en-es), comprueba SHA-256 y agrupa por texto inglés normalizado para mantener las repeticiones en la misma partición. La división produce 84,218 pares de entrenamiento y 9,252 de validación. El BPE de bytes incluido se entrenó con los dos idiomas de la primera partición. No hace falta reconstruirlo.

| Cobertura sobre los 93,470 pares antes del filtro de longitud | Inglés | Español |
|---|---:|---:|
| Tokens desconocidos con los JSON de main | 18,095 | 56,723 |
| Frases con al menos un desconocido en main | 11,928 (12.76 %) | 33,978 (36.35 %) |
| Frases con algún desconocido con el BPE | 0 | 0 |

El BPE puede representar nombres y palabras nuevas en fragmentos. Esa cobertura no garantiza que aprenda a traducirlos. A longitud 128 caben 82,895 pares de entrenamiento y 9,090 de validación. Se omiten 1,485 pares largos sin truncarlos. A longitud 256 caben 93,385 pares en total.

```bash
python dataset.py
python dataset.py --crear-bpe datos/otro_bpe.json
```

El primer comando reproduce los conteos y el segundo entrena una copia aparte. Para usar datos propios, `--archivo` acepta un Parquet con una columna `translation` que contenga los campos de texto `en` y `es`. Para una aplicación conversacional conviene entrenar también con diálogos bilingües y reservar conversaciones independientes para medir generalización.

## Traducir y evaluar

La inferencia usa CPU por defecto y admite `--dispositivo cuda` con una instalación compatible de PyTorch. Usa `ultimo.pt` si todavía no ha terminado la primera época.

```bash
python inference.py pesos/flujo/mejor.pt --texto "Can we meet tomorrow at noon?"
python inference.py pesos/flujo/mejor.pt --flujo
python inference.py pesos/flujo/mejor.pt --evaluar 200
```

En `--flujo`, escribe fragmentos terminados en palabras completas, uno por línea. Se inserta un espacio entre fragmentos. Una línea vacía indica fin de frase. Cada salida muestra el prefijo español acumulado. La clase `Sesion` permite entregar identificadores de tokens directamente.

La política [wait-k](https://aclanthology.org/P19-1289/) se aplica aquí sobre tokens BPE. Con `--espera 5`, el primer token de salida puede ver los primeros cinco de entrada y cada paso posterior puede leer uno más. El codificador causal y la máscara de atención cruzada impiden consultar el futuro. Se reutilizan claves y valores del codificador, del decodificador y de la atención cruzada. El modo por frases utiliza un codificador bidireccional y requiere la entrada completa.

Para decidir entre espera 0, 5 y 9, entrena en carpetas separadas con el mismo presupuesto y evalúa sobre las mismas frases. El comando de evaluación informa BLEU, chrF y milisegundos por frase sobre las primeras entradas de validación que caben. Para comparar perfiles con distintos vocabularios, usa un conjunto común que quepa en ambos. Mide también el tiempo hasta el primer fragmento y el retraso frente al hablante en el dispositivo de destino. La entrada actual es texto y la decodificación es voraz. Una aplicación de voz necesita reconocimiento incremental de audio y, para responder en voz, síntesis.

## Verificación local

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m unittest -v
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python train.py --dispositivo cpu --perfil prueba --lote 4 --longitud 32 --pasos 2 --carpeta pesos/prueba
```

Se probaron en CPU el entrenamiento con datos reales, la reanudación, la equivalencia de la caché con la decodificación completa, las máscaras, la cobertura y la importación de una instancia de la arquitectura de main con pesos de prueba. No se han medido rendimiento o consumo en una v5e-1 física. Esta rama incluye el tokenizador y el código para entrenar, sin pesos modernos entrenados.
