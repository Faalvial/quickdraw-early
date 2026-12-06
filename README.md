# ¿Cuántos trazos bastan? Reconocimiento temprano de bocetos con CNN en Quick, Draw!

Proyecto final de CC421 Inteligencia Artificial, UNI, 2026-II.

**Pregunta.** ¿Con cuántos trazos reconoce una CNN un dibujo, y por qué algunas categorías necesitan más?

Se entrenan tres modelos sobre 30 categorías de Quick, Draw! (5 pares confundibles y 20 al azar; 10 000 dibujos reconocidos por categoría) y se evalúan con cada prefijo de cada dibujo:

- **M1**, perceptrón multicapa, como referencia;
- **M2**, CNN entrenada con dibujos completos;
- **M2-P**, la misma CNN entrenada con prefijos: en cada época, la mitad de las veces el dibujo completo y si no un prefijo al azar (esquema mixto, adoptado con validación; ver `docs/04`).

## Empezar

Lean [`docs/00_como_ejecutar.md`](docs/00_como_ejecutar.md). En resumen: suban esta carpeta y `muestra_30` a `MyDrive/quickdraw-early/`, abran `notebooks/proyecto_quickdraw.ipynb` en Colab con GPU y ejecuten todo; primero con `MODO_RAPIDO = True` para comprobar que corre.

## Estructura

| Ruta | Qué hay | Documento | Responsable |
|---|---|---|---|
| `notebooks/proyecto_quickdraw.ipynb` | Todo el proyecto, en orden, con "Ejecutar todas" | [00](docs/00_como_ejecutar.md) | Elias |
| `notebooks/proyecto_quickdraw_ejecutado.ipynb` | El mismo notebook con las salidas de la corrida oficial (validación, latencia, prueba y duración) | [00](docs/00_como_ejecutar.md) | — |
| `quickdraw/config.py` | Todos los parámetros en un solo lugar | [00](docs/00_como_ejecutar.md) | — |
| `quickdraw/datos.py`, `quickdraw/duracion.py`, `datos/download_sample.py` | Muestra, particiones por dibujo, tabla de hechos, duración | [01](docs/01_datos.md) | Elias |
| `quickdraw/raster.py` | Prefijos, normalización causal, rasterización y caché | [02](docs/02_prefijos_y_rasterizacion.md) | Jorly |
| `quickdraw/modelos.py` | M1, M2 y M2-P | [03](docs/03_modelos.md) | Cristian |
| `quickdraw/entrenar.py` | Entrenamiento, checkpoints y búsqueda de hiperparámetros | [04](docs/04_entrenamiento_y_busqueda.md) | Cristian |
| `quickdraw/metricas.py`, `quickdraw/figuras.py`, `quickdraw/tablas.py` | Exactitud por fracción, AUC progresiva, k*, confusión, figuras y tablas LaTeX | [05](docs/05_metricas.md) | Omar |
| `quickdraw/estadistica.py`, `quickdraw/hipotesis.py` | Bootstrap, McNemar, Spearman y criterios de H1, H2, H4 y H5 | [06](docs/06_estadistica_e_hipotesis.md) | Omar (H2: Cristian; H4: Farid) |
| `quickdraw/analisis.py` | Confundibilidad en el espacio de la CNN, t-SNE y pares | [07](docs/07_analisis_h4.md) | Farid |
| `demo/demo.py`, `notebooks/demo.ipynb` | Demo en Gradio | [08](docs/08_demo.md) | Jorly |
| `quickdraw/experimentos.py` | Las etapas que llama el notebook | [00](docs/00_como_ejecutar.md) | — |
| `tests/` | Pruebas automáticas (`pytest tests`) | — | — |

## Hipótesis

| Hip. | Mitad de la pregunta | Se confirma si (en las 3 semillas) |
|---|---|---|
| H1 | ¿Con cuántos trazos? | M2 pierde más de 10 puntos de exactitud a mitad del dibujo, con McNemar p < 0,05 |
| H2 | ¿Con cuántos trazos? | M2-P tiene más AUC progresiva que M2 (IC 95 % > 0) sin perder más de 1 punto al final |
| H5 | ¿Con cuántos trazos? | M2-P acierta de forma estable antes del último trazo en más del 50 % de los dibujos |
| H4 | ¿Por qué algunas necesitan más? | Las categorías más confundibles en el espacio de M2 necesitan más trazos en M2-P (Spearman ρ > 0, p < 0,05) |

## Resultados en prueba

Evaluación única del 06/12/2026, con los modelos congelados (media ± desviación de las semillas). El detalle está en `notebooks/proyecto_quickdraw_ejecutado.ipynb`, sección 7.

| Modelo | Exactitud final | Top-3 | AUC progresiva |
|---|---|---|---|
| M1 (1 semilla) | 72,4 % | 90,0 % | 0,522 |
| M2 | 83,5 ± 0,6 % | 95,9 ± 0,3 % | 0,620 ± 0,011 |
| M2-P | 83,2 ± 0,6 % | 95,6 ± 0,3 % | 0,689 ± 0,006 |

Las cuatro hipótesis se confirman en las tres semillas: M2 pierde 22,0 a 23,4 puntos de f = 1 a f = 0,5 (H1); M2-P gana +0,059 a +0,088 de AUC progresiva y pierde como mucho 0,91 puntos al final (H2); Spearman ρ = 0,86 a 0,89 (H4); M2-P acierta de forma estable antes del último trazo en el 76,9 a 78,2 % de los dibujos con K ≥ 3 (H5).

## Ejemplos de ejecución

```bash
# Pruebas automáticas (sin datos reales, en un par de minutos)
pip install -r requirements.txt
pytest tests
```

```python
# En Colab, comprobar de punta a punta en ~1 minuto: en la primera celda del notebook
MODO_RAPIDO = True          # luego "Entorno de ejecución → Ejecutar todas"

# Entrenar o cargar solo un modelo
modelos = E.entrenar_modelos(cfg, D, hp, nombres=("M2-P",))

# Abrir la demo al final del notebook principal
!pip install -q gradio
from demo.demo import lanzar
lanzar(cfg, D, modelos)
```

Más detalle en [`docs/00_como_ejecutar.md`](docs/00_como_ejecutar.md) (qué se guarda, cómo retomar y qué borrar al modificar algo) y [`docs/08_demo.md`](docs/08_demo.md).

## Reproducibilidad

- Semilla de la muestra y de las particiones: 2026. Los `key_id` de cada partición se guardan en `trabajo/resultados/particiones/`.
- Semillas de entrenamiento: 0, 1 y 2.
- El conjunto de prueba se usa una sola vez, cambiando `USAR_PRUEBA` a `True`; ya se hizo el 06/12/2026 (ver el notebook ejecutado). En `notebooks/proyecto_quickdraw.ipynb` queda en `False` para quien lo vuelva a correr.

## Uso de IA

El código de este repositorio y el borrador del paper se generaron con asistencia de IA (Claude) a partir del plan del grupo, y el grupo los revisó y modificó. Se declara en la DUIA del entregable final (Nivel 3).
