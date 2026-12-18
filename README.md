# Traductor inglés ↔ español en TPU v5e-1

## V2 · 44,708,864 parámetros

[**Abrir TPU_V2.ipynb en Colab**](https://colab.research.google.com/github/charbelochoa/transformer-translator_first_try/blob/TPU/TPU_V2.ipynb)

Selecciona v5e-1 y ejecuta el cuaderno en una sesión nueva. Monta Drive para que el entrenador conserve los pesos en `Mi unidad/Traductor_TPU/v2_44m`. El directorio local es `/content/pesos_v2`. El perfil requiere los archivos actualizados de la rama TPU. Con las dependencias instaladas, inicia o reanuda con el mismo comando.

```python
!python train.py --perfil v2
```

| Configuración | V2 |
|---|---|
| Arquitectura | 6 capas de codificador, 4 de decodificador, dimensión 512, 8 cabezas, SwiGLU de 1,408 |
| Vocabulario y espera | BPE bilingüe de 16,384, espera de 5 tokens |
| Entrenamiento | 690,124 pares, 1,380,248 ejemplos por época |
| Validación | 9,519 pares de OPUS Books y 3,000 de Tatoeba |
| Lote y duración | 64 ejemplos, 21,567 pasos por época, 20 épocas, 431,340 pasos |
| Recuperación | Cada 5,000 pasos y al terminar cada época. Una interrupción puede perder hasta 4,999 pasos |
| Exportación | Se conserva el modelo con menor pérdida media de validación y su ZIP de inferencia |

El modelo parte de pesos nuevos. Se conserva el BPE anterior y la partición de libros para comparar las dos versiones. La pérdida agregada de V2 incluye conversación, por lo que conviene comparar BLEU y chrF por corpus y dirección. Estima la duración con los pasos por segundo de esta corrida tras la compilación. Si el lote de 64 excede la memoria de la TPU, usa `--lote 32` desde el comienzo en rutas nuevas.

```bash
python inference.py /content/pesos_v2/mejor.pt --direccion es-en --texto "¿Podrías llamarme mañana?"
python inference.py /content/pesos_v2/mejor.pt --direccion en-es --evaluar 500 --corpus tatoeba
python inference.py /content/pesos_v2/mejor.pt --direccion es-en --evaluar 500 --corpus libros
```

Las descargas se verifican con SHA-256. Se añaden [Tatoeba v2023-04-12](https://opus.nlpl.eu/datasets/Tatoeba) de los colaboradores de Tatoeba ([CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/)) y una de cada cinco filas de [Europarl v8](https://www.statmt.org/europarl/) de Philipp Koehn, distribuidos por [OPUS, J. Tiedemann, 2012](https://aclanthology.org/L12-1246/). Se filtran duplicados de pares adicionales, textos idénticos, segmentos desproporcionados y coincidencias con validación en cualquier idioma. La reserva de Tatoeba excluye frases presentes en los libros. Revisa las condiciones de cada corpus para el uso previsto. Con `--archivo` se usa únicamente el Parquet indicado.

Se confirmó el recuento sobre el corpus completo y se ejecutó una época de V2 en CPU con una muestra reducida. El rendimiento y la calidad final en TPU quedan por medir.

## Versión anterior · 18,094,080 parámetros

[**Abrir TPU.ipynb en Colab**](https://colab.research.google.com/github/charbelochoa/transformer-translator_first_try/blob/TPU/TPU.ipynb) · [Código original en main](https://github.com/charbelochoa/transformer-translator_first_try/tree/main) · [Pesos originales en Drive](https://drive.google.com/drive/folders/10OsxWC3kLNTw34Hq1TNlqL5stAh-TK5N?usp=drive_link)

Selecciona **TPU v5e-1** en una sesión nueva de Colab y ejecuta todas las celdas del cuaderno. Autoriza el montaje de Drive. El entrenamiento predeterminado recorre **20 épocas** de inglés a español y de español a inglés con un solo modelo de 18,094,080 parámetros. El límite total es de **103,080 pasos** con el corpus y el lote predeterminados.

El modelo bilingüe comienza desde cero. Esta versión cambia la partición, los identificadores del BPE y la tarea. Usa todos los archivos de la misma versión. Los pesos anteriores de main se pueden importar al perfil original de una dirección.

## Si ya tienes los archivos en Colab

Actualiza desde la rama TPU y coloca juntos `train.py`, `config.py`, `dataset.py`, `model.py`, `inference.py`, `bpe.json` y `requirements-tpu.txt`. En un entorno compatible de Python 3.12, ejecuta una vez la instalación y monta Drive.

```python
!python -m pip install -q -r requirements-tpu.txt
from google.colab import drive
drive.mount("/content/drive")
```

Para iniciar o recuperar el entrenamiento completo, ejecuta la misma celda.

```python
!python train.py
```

Si el entorno preinstalado de Colab presenta conflictos de dependencias, usa el cuaderno enlazado arriba. Instala TorchTPU y Python 3.12 en un entorno aislado.

## Pesos y descargas

El entrenador guarda primero en `/content/pesos/`. Si Drive está montado en `/content/drive`, también copia en `Mi unidad/Traductor_TPU/bilingue_v2/`. El almacenamiento local desaparece al eliminar el entorno de ejecución. Comprueba que el registro muestre el respaldo antes de cerrarlo.

| Archivo | Cuándo se actualiza | Para qué sirve |
|---|---|---|
| `ultimo.pt` | Cada 500 pasos, al concluir cada época y al cumplir un límite explícito de pasos | Reanudar con pesos, optimizador, estado aleatorio y posición en la época |
| `mejor.pt` | Cuando mejora la media de las pérdidas de validación de ambos sentidos | Traducir con la mejor versión validada |
| `traductor.zip` | Junto con el mejor modelo, a partir de la primera época | Descargar pesos, BPE, código de inferencia y dependencias en un solo archivo |

Si Colab se desconecta, monta la misma unidad y repite el comando. Se compara el paso de las copias íntegras y se recupera la más avanzada. La escritura usa archivos temporales y el guardado anterior permanece disponible hasta reemplazarlo. Si falla una copia a Drive, el entrenamiento continúa con una advertencia y conserva el archivo local. Las actualizaciones posteriores al último respaldo pueden perderse si se elimina la máquina.

Descarga `traductor.zip` desde Drive o usa esta celda después de la primera validación.

```python
from google.colab import files
files.download("/content/pesos/traductor.zip")
```

## Elegir un modelo

| Perfil | Parámetros | Codificador / decodificador | Vocabulario | Uso |
|---|---:|---:|---|---|
| moderno | 18,094,080 | 4 / 2 | BPE compartido de 16,384 | Ambas direcciones, con espera inicial de 5 tokens |
| original | 89,986,928 | 6 / 6 | WordLevel de 29,549 y 30,000 | Importar los pesos de main, solo inglés a español |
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
python train.py
```

Para entrenar por frases completas desde cero, usa otra carpeta.

```bash
python train.py --espera 0 --carpeta pesos/frases
```

Para aprovechar el entrenamiento anterior, indica la ruta local de un archivo de main. La importación carga los parámetros y reinicia AdamW, el conteo y el calendario de aprendizaje. Los JSON originales siguen intactos. La partición original fue aleatoria y puede haber incluido ejemplos de la validación actual.

```bash
python train.py --perfil original --pesos-main weights/tmodel_14.pt --lote 8 --tasa 0.0001 --carpeta pesos/original
python train.py --perfil original --reanudar --lote 8 --tasa 0.0001 --carpeta pesos/original
```

Sustituye `tmodel_14.pt` por el archivo disponible. Con longitud 128 se regeneran las primeras 128 posiciones sinusoidales. Usa `--longitud 350` para conservar el límite de main y reduce el lote si falta memoria.

### Ajustes de entrenamiento

- **Cómputo.** BF16 en operaciones compatibles, pérdida en FP32 y [compilación con TorchTPU](https://torchtpu.readthedocs.io/en/latest/how_torchtpu_works/). Cada par se tokeniza una vez por sesión. Las máscaras se generan en el dispositivo. Con longitud máxima 128 se agrupan los ejemplos en lotes de 64 o 128 posiciones. Solo se recortan posiciones de relleno. Las filas adicionales del último lote se ignoran en la pérdida. El compilador puede tardar al recibir cada forma por primera vez.
- **Optimización.** AdamW, calentamiento lineal de 1,000 pasos hasta 0.0005, descenso inversamente proporcional a la raíz del paso, norma de gradiente máxima 1 y suavizado de etiquetas 0.1. La pérdida se promedia sobre tokens de destino válidos.
- **Reanudación.** Conserva el mismo perfil, espera, longitud, lote, semilla, tasa, calentamiento, tokenizador y corpus. `--pasos` limita los pasos adicionales y `--epocas` fija el máximo total. Con rutas personalizadas, indica `--carpeta` y `--respaldo` explícitamente. `--sin-respaldo` desactiva la copia automática.
- **Diagnóstico.** Si falta memoria, prueba `--lote 16` en otra carpeta. Usa `--sin-compilar` para aislar problemas de compilación y `--fp32` para comprobar la precisión. No extrapoles el tiempo de una A100 a la TPU.

## Datos y tokenizadores

El script descarga [OPUS Books en-es](https://huggingface.co/datasets/Helsinki-NLP/opus_books/tree/1f9f6191d0e91a3c539c2595e2fe48fc1420de9b/en-es), comprueba SHA-256 y agrupa las parejas que comparten el texto normalizado en cualquiera de los dos idiomas. La división se realiza antes de invertir las parejas y produce 83,789 pares de entrenamiento y 9,681 de validación. El BPE de bytes incluido se entrenó con los dos idiomas de la primera partición. No hace falta reconstruirlo.

| Cobertura sobre los 93,470 pares antes del filtro de longitud | Inglés | Español |
|---|---:|---:|
| Tokens desconocidos con los JSON de main | 18,095 | 56,723 |
| Frases con al menos un desconocido en main | 11,928 (12.76 %) | 33,978 (36.35 %) |
| Frases con algún desconocido con el BPE | 0 | 0 |

El BPE puede representar nombres y palabras nuevas en fragmentos. Esa cobertura no garantiza que aprenda a traducirlos. A longitud 128 caben 82,452 pares de entrenamiento y 9,519 de validación. Se omiten 1,499 pares largos sin truncarlos. A longitud 256 caben 93,383 pares en total.

Cada par genera dos ejemplos. El primer token del codificador indica el idioma de salida con `<2es>` o `<2en>`. El decodificador comienza con `[SOS]`. Las marcas de idioma quedan fuera de la traducción. Por época se procesan 164,904 ejemplos de entrenamiento en 5,154 lotes de 32 y se validan 9,519 traducciones en cada dirección.

```bash
python dataset.py
python dataset.py --crear-bpe datos/otro_bpe.json
```

El primer comando reproduce los conteos y el segundo entrena una copia aparte. Para usar datos propios, `--archivo` acepta un Parquet con una columna `translation` que contenga los campos de texto `en` y `es`. Para una aplicación conversacional conviene entrenar también con diálogos bilingües y reservar conversaciones independientes para medir generalización.

## Traducir y evaluar

La inferencia usa CPU por defecto y admite `--dispositivo cuda` con una instalación compatible de PyTorch. Usa `ultimo.pt` si todavía no ha terminado la primera época.

```bash
python inference.py pesos/mejor.pt --direccion en-es --texto "Can we meet tomorrow at noon?"
python inference.py pesos/mejor.pt --direccion es-en --texto "¿Podemos vernos mañana al mediodía?"
python inference.py pesos/mejor.pt --direccion es-en --flujo
python inference.py pesos/mejor.pt --direccion en-es --evaluar 200
python inference.py pesos/mejor.pt --direccion es-en --evaluar 200
```

En Colab sustituye `pesos/mejor.pt` por `/content/pesos/mejor.pt` si cambias de directorio. Si usas el ZIP extraído, ejecuta `python -m pip install -r requirements.txt` desde su carpeta y usa `mejor.pt` en los comandos.

En `--flujo`, escribe fragmentos terminados en palabras completas, uno por línea. Se inserta un espacio entre fragmentos. Una línea vacía indica fin de frase. Cada salida muestra la traducción acumulada. La clase `Sesion` permite entregar identificadores de tokens directamente.

La política [wait-k](https://aclanthology.org/P19-1289/) se aplica aquí sobre tokens BPE. Con `--espera 5`, el primer token de salida puede ver los primeros cinco de entrada y cada paso posterior puede leer uno más. El codificador causal y la máscara de atención cruzada impiden consultar el futuro. Se reutilizan claves y valores del codificador, del decodificador y de la atención cruzada. El modo por frases utiliza un codificador bidireccional y requiere la entrada completa.

Para decidir entre espera 0, 5 y 9, entrena en carpetas separadas con el mismo presupuesto y evalúa sobre las mismas frases. El comando de evaluación informa BLEU, chrF y milisegundos por frase sobre las primeras entradas de validación que caben. Para comparar perfiles con distintos vocabularios, usa un conjunto común que quepa en ambos. Mide también el tiempo hasta el primer fragmento y el retraso frente al hablante en el dispositivo de destino. La entrada actual es texto y la decodificación es voraz. Una aplicación de voz necesita reconocimiento incremental de audio y, para responder en voz, síntesis.

## Verificación local

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m unittest -v
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python train.py --dispositivo cpu --perfil prueba --lote 4 --longitud 32 --pasos 2 --carpeta pesos/prueba
```

Se probaron en CPU los primeros pasos del modelo completo con OPUS Books, un ciclo de 20 épocas con una muestra pequeña y el perfil de prueba, la restauración de una copia en otra carpeta, la reanudación, la equivalencia de la caché con la decodificación completa, las máscaras, la cobertura y la importación de una instancia de la arquitectura de main con pesos de prueba. No se han medido rendimiento o consumo en una v5e-1 física. Esta rama incluye el tokenizador y el código para entrenar, sin pesos modernos entrenados.
