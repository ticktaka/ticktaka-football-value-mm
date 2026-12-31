# fvmm: creación de mercado sobre el valor de futbolistas

[English](README.md)

Algunos derivados no siguen a un activo que cotiza. Su referencia es una *tasación*: el valor de mercado publicado
de un futbolista, que cambia a saltos unas pocas veces al año. Crear mercado en un contrato así es poco habitual
por tres motivos: no hay con qué cubrirse, las órdenes del propio creador de mercado suelen ser casi todo el libro,
y el único dato que de verdad importa es cuál será el próximo valor publicado.

Este repositorio contiene lo que usamos para cotizar estos contratos:

- **un modelo de valor justo** que pronostica la próxima tasación a partir del historial de valores, la edad, la
  posición y la atención en la Wikipedia en inglés (árboles de gradient boosting, evaluados año a año sin mirar al
  futuro);
- **un modelo de cotización** que convierte el pronóstico en un precio central que se mueve con suavidad, se
  inclina contra el inventario, nunca se adelanta demasiado al precio de marca y no dispara los cortacircuitos,
  más la lógica de escalera que mantiene ambos lados del libro con profundidad haciendo una sola acción por vez;
- **dos simuladores**: una prueba de estrés de la maquinaria de cotización contra un libro ficticio, y un mercado
  de varios estilos donde seis creadores de mercado con creencias y velocidades distintas comparten un mismo motor
  de casamiento;
- **un creador de mercado real solo-pasivo** (post-only) para una cuenta, con un adaptador REST, un modo de prueba
  sin envío de órdenes y tests contra un mercado en memoria.

Los métodos, la evaluación y las referencias están en [docs/methods.es.md](docs/methods.es.md)
([English](docs/methods.md)).

## Contexto

El código nació al cotizar contratos perpetuos sobre el valor de mercado de futbolistas en
[Tick-Taka](https://www.tick-taka.com); por eso el adaptador de `fvmm/live/venue.py` y la fuente de datos por
defecto del pronosticador hablan su API pública. Nada más depende del mercado: implemente los ocho métodos de la
interfaz de mercado para otra API y el resto funciona igual.

## Contenido

| Ruta | Qué es |
|---|---|
| `fvmm/features.py` | variables del modelo, comunes al entrenamiento y a la predicción en vivo |
| `fvmm/trees.py` | evaluador en Python puro de modelos JSON de xgboost (sin dependencias en ejecución) |
| `fvmm/train.py` | entrenamiento y evaluación año a año con sus datos (requiere numpy, pandas, xgboost) |
| `fvmm/predict.py` | predicciones horarias para cada símbolo listado, a partir de datos públicos |
| `fvmm/feed.py` | cómo usa el creador de mercado las predicciones: tope, entrada gradual, antigüedad, control de tasación |
| `fvmm/quoting.py` | creencia, precio central, sesgo por inventario, formas de escalera, función de decisión, seis estilos |
| `fvmm/sim/` | prueba de estrés (`stress`), mercado de varios estilos (`multi`), centro de paseo aleatorio y oscilación de mercado |
| `fvmm/live/` | creador de mercado solo-pasivo, adaptador de mercado, cliente REST firmado |
| `examples/` | generador de datos sintéticos, configuración y títulos de artículos de ejemplo |
| `tests/` | tests unitarios y del creador de mercado contra un mercado ficticio |

No se incluyen datos de valores de mercado, datos de Wikipedia ni pesos entrenados.

## Inicio rápido

Python 3.9 o superior. El modelo de cotización, los simuladores, el pronosticador y el creador de mercado usan solo
la biblioteca estándar.

```bash
pip install -e ".[train,test]"   # o simplemente: pip install -e .
python -m pytest                 # unos 10 segundos
```

Simular:

```bash
python -m fvmm.sim.stress --hours 24                     # centro de paseo aleatorio contra un libro ficticio
python -m fvmm.sim.stress --center fair --view -0.07     # un centro que sigue un pronóstico de -7 %
python -m fvmm.sim.multi --hours 30 --seeds 4            # seis estilos en un mismo libro
```

Entrenar con datos sintéticos (sustitúyalos por los suyos; vea "Datos de entrenamiento" en los métodos):

```bash
python examples/make_synthetic_data.py data/synthetic --players 300
python -m fvmm.train data/synthetic models/
```

Predecir y cotizar:

```bash
cp examples/titles.example.json titles.json        # símbolo -> artículo de la Wikipedia en inglés
python -m fvmm.predict --models models/ --titles titles.json --out predictions.json \
    --user-agent "su-bot/0.1 (contacto: usted@example.org)"
cp examples/config.example.json config.json        # ponga sus símbolos y su profundidad
python -m fvmm.live.maker --config config.json     # prueba: lee datos públicos, no envía nada
```

`fvmm.predict` debe ejecutarse una vez por hora (cron, un temporizador de systemd). Operar con `--live` requiere
`FVMM_API_KEY` y `FVMM_API_SECRET` en el entorno; las claves nunca van en el archivo de configuración.

## Resultados en un párrafo

En una evaluación año a año sin mirar al futuro, con jugadores que valen al menos 10 M€, el modelo comete un 11 %
menos de error absoluto que "el valor no cambiará" en el conjunto y un 16 % menos desde 2024, y acierta la
dirección del próximo cambio entre el 75 % y el 80 % de las veces; las variables de Wikipedia aportan entre un
cuarto y un tercio de esa mejora. Por encima de 50 M€ la mejora es menor (4 % en el conjunto, 10 % desde 2024). El
pronóstico es más débil cuando han pasado más de cuatro meses desde la última tasación. Los detalles, las
salvedades y las tablas están en los métodos.

## Avisos de seguridad

- El creador de mercado real es **solo-pasivo** y de **una sola cuenta**: nunca envía órdenes IOC ni de mercado,
  nunca opera consigo mismo y cancela sus propias órdenes contrarias antes de cotizar a través de ellas. Úselo en
  una cuenta dedicada solo a esto: toda orden abierta de esa cuenta en un símbolo configurado se trata como suya.
- No añade movimiento artificial al precio. El centro de paseo aleatorio, la oscilación común del mercado, el ruido
  de opinión y los cruces entre mesas existen solo en los simuladores.
- Empiece con el modo de prueba y después con poca profundidad. Revise las reglas de su mercado para creadores de
  mercado y para el uso de la API.
- Nada de esto es asesoramiento de inversión, y la precisión pasada de un pronóstico dice poco sobre beneficios
  futuros.

## Datos y licencias

El código está bajo la [Licencia Apache 2.0](LICENSE). Los datos no: los valores de mercado publicados pertenecen a
quien los publica, y necesita el derecho a usar cualquier historial de valores con el que entrene. Los datos de
visitas de Wikimedia se publican bajo CC0; Wikimedia pide a los clientes automáticos que se identifiquen con un
User-Agent descriptivo.

## Cómo citar

```bibtex
@software{fvmm,
  title  = {fvmm: market making on football player values},
  year   = {2026},
  note   = {Fair-value model, quoting model, simulators and a post-only maker},
  license = {Apache-2.0}
}
```
