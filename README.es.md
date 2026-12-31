<h1 align="center">fvmm</h1>

<p align="center">
  <b>Creación de mercado sobre el valor de futbolistas</b><br>
  Pronosticar la próxima tasación · cotizar a su alrededor · sin tomar liquidez ni cruzarse con uno mismo
</p>

<p align="center">
  <a href="docs/methods.es.md">Métodos</a> ·
  <a href="#inicio-rápido">Inicio rápido</a> ·
  <a href="README.md">English</a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/kpis-es-dark.svg">
  <img alt="Jugadores de al menos 10 M€, años de prueba 2024 a 2026: dirección de la próxima tasación acertada en el 80 % de los casos, 16 % menos error absoluto que «sin cambio», correlación de 0,58 entre pronóstico y resultado" src="docs/figures/kpis-es-light.svg">
</picture>

## El problema

El contrato sigue una **tasación**, no un precio negociado: el valor de mercado publicado de un futbolista, que
cambia a saltos unas pocas veces al año.

| Qué cambia | Qué implica |
|---|---|
| **No hay con qué cubrirse** | los límites de inventario son el sistema de riesgo |
| **Tus órdenes son casi todo el libro** | las señales de flujo de órdenes te reflejan a ti |
| **Un solo dato decide el resultado** | cuál será el próximo valor publicado |

## Cómo funciona

```mermaid
flowchart TB
  subgraph F["1 · Pronóstico, cada hora"]
    direction LR
    D["Historial de valores<br/>edad · posición"] --> T["Árboles con gradient boosting"]
    W["Visitas en Wikipedia"] --> T
    T --> P["Pronóstico de la próxima tasación<br/>limitado a ±8 %"]
  end
  subgraph Q["2 · Cotización, cada pocos segundos"]
    direction LR
    C["Precio central<br/>límites de velocidad · banda · adelanto"] --> K["Sesgo por inventario"]
    K --> L["Escalera solo-pasiva"] --> V[("Mercado")]
  end
  F --> Q
```

## Resultados

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/accuracy-es-dark.svg">
  <img alt="Menos error absoluto que predecir sin cambio. Jugadores de al menos 10 M€: 7,8 % solo con el historial de valores, 11,3 % con la atención en Wikipedia (2019-2026); 12,5 % y 16,3 % (2024-2026). Jugadores de al menos 50 M€: -0,2 % y 4,3 % (2019-2026); 4,2 % y 10,4 % (2024-2026)." src="docs/figures/accuracy-es-light.svg">
</picture>

> [!NOTE]
> La ventaja se apaga **cuatro meses después de una tasación**, justo cuando se acerca una gran revisión.
> [Por qué, y las demás salvedades →](docs/methods.es.md#evaluación)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/paths-es-dark.svg">
  <img alt="Trayectorias simuladas. Izquierda: con un pronóstico de -7 % el precio central baja a cerca de -5 % en tres horas y se queda ahí. Derecha: tras una revisión de +20 % el centro sube 10 puntos en 10 minutos, el límite de velocidad, y alcanza la nueva referencia en una hora más o menos; el precio de marca lo sigue." src="docs/figures/paths-es-light.svg">
</picture>

## Inicio rápido

```bash
pip install -e ".[train,test]"
python -m pytest                                    # ~10 s
```

```bash
python -m fvmm.sim.multi --hours 30 --seeds 4       # seis estilos de cotización en un libro simulado
```

```bash
python examples/make_synthetic_data.py data/fake    # datos inventados con el formato de entrenamiento
python -m fvmm.train data/fake models/
python -m fvmm.predict --models models/ --titles examples/titles.example.json \
    --user-agent "su-bot/0.1 (usted@example.org)"
cp examples/config.example.json config.json         # ponga sus símbolos y su profundidad
python -m fvmm.live.maker --config config.json      # prueba: lee datos públicos, no envía nada
```

> [!IMPORTANT]
> **Solo-pasivo · una cuenta · sin movimiento artificial.** El creador de mercado real nunca toma liquidez ni
> opera consigo mismo. Los paseos aleatorios, las oscilaciones de mercado y los cruces existen solo en los
> simuladores. `--live` lee `FVMM_API_KEY` y `FVMM_API_SECRET` del entorno, nunca de la configuración.

## Contenido

| Parte | Módulos |
|---|---|
| **Pronóstico** | `features` · `train` · `trees` · `predict` · `feed` |
| **Cotización** | `quoting`: creencia, precio central, sesgo por inventario, escalera, seis estilos |
| **Simulación** | `sim.stress` · `sim.multi` |
| **Operación** | `live.maker` · `live.venue` · `live.client` |

<sub>En ejecución solo usa la biblioteca estándar. No se incluyen datos de valores de mercado, datos de Wikipedia ni pesos entrenados.</sub>

## Contexto

Nació al cotizar contratos perpetuos sobre el valor de mercado de futbolistas en
[Tick-Taka](https://www.tick-taka.com). El adaptador habla su API pública; cualquier mercado que implemente los ocho
métodos de `fvmm/live/venue.py` funciona igual.

## Licencia

Código: [Apache-2.0](LICENSE). Los datos son de quien los publica: necesita el derecho a usar cualquier historial de
valores con el que entrene. Las visitas de Wikimedia son CC0.

<details>
<summary>Cómo citar</summary>

```bibtex
@software{fvmm,
  title   = {fvmm: market making on football player values},
  year    = {2026},
  note    = {Fair-value model, quoting model, simulators and a post-only maker},
  license = {Apache-2.0}
}
```

</details>
