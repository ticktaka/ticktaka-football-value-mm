# Métodos

[English](methods.md)

1. [El contexto](#1-el-contexto)
2. [Modelo de valor justo](#2-modelo-de-valor-justo)
3. [Modelo de cotización](#3-modelo-de-cotización)
4. [Simulación](#4-simulación)
5. [El creador de mercado real](#5-el-creador-de-mercado-real)
6. [Datos de entrenamiento](#6-datos-de-entrenamiento)
7. [Limitaciones](#7-limitaciones)
8. [Referencias](#8-referencias)

## 1. El contexto

> [!NOTE]
> **En una línea:** pronosticar el próximo valor publicado, tratar los límites de inventario como el sistema de
> riesgo y seguir rápido una nueva tasación sin atravesar nunca un cortacircuitos.

El contrato es un futuro perpetuo cuyo precio de referencia es el valor de mercado publicado de un futbolista. Un
pago de financiación (funding) acerca el precio negociado a esa referencia, y la referencia cambia a saltos: una
gran revisión de muchos jugadores unas pocas veces al año y actualizaciones individuales más pequeñas entre medias.
Los precios se expresan en miles de euros, así que un jugador tasado en 80 M€ cotiza en torno a 80.000.

De ahí se siguen tres cosas que dan forma a todo lo demás.

- **El dato que importa es la próxima tasación.** Las señales de flujo de órdenes que funcionan en libros líquidos
  (micro-precio, desequilibrio del flujo de órdenes) suponen muchos participantes independientes (Stoikov 2018;
  Cont, Kukanov y Stoikov 2014). Cuando las órdenes del propio creador de mercado son casi todo el libro, el libro
  refleja sobre todo al creador de mercado. Lo que aporta información es un pronóstico del próximo valor publicado.
- **El inventario no se puede cubrir.** No hay mercado al contado donde descargar el riesgo, así que los controles
  clásicos de inventario (Ho y Stoll 1981; Avellaneda y Stoikov 2008; Guéant, Lehalle y Fernandez-Tapia 2013) son
  la principal herramienta de riesgo, no un detalle de optimización.
- **La selección adversa se concentra en el tiempo.** En periodos normales casi nadie sabe más que el creador de
  mercado. En torno a una revisión, quien vea primero el nuevo valor es un operador informado en el sentido de
  Glosten y Milgrom (1985), y las cotizaciones desfasadas se las llevan. El centro debe seguir rápido a una nueva
  referencia, pero sin atravesar los cortacircuitos de un salto.

## 2. Modelo de valor justo

> [!NOTE]
> **Resultado:** 11 % menos error que «sin cambio» en el conjunto y 16 % desde 2024, con la dirección acertada el
> 75-80 % de las veces. Más débil por encima de 50 M€ y pasados cuatro meses desde una tasación.

### Objetivo y muestras

El modelo predice y = ln(próximo valor publicado / valor publicado actual) en cualquier día entre dos tasaciones.

Las muestras salen de cada intervalo entre dos tasaciones consecutivas de un jugador con un valor inicial de al
menos 10 M€, una duración de 20 a 430 días y una edad de 15 a 42 años. Dentro de un intervalo, "hoy" es el día 7,
21, 35, ... después de la primera tasación. Las variables usan solo lo que se sabía ese día; el objetivo es el
cambio al final del intervalo. Cada día muestreado pesa 1 / (número de días muestreados en su intervalo), de modo
que cada intervalo pesa 1 y los intervalos largos no dominan.

### Variables

Todas las variables las calcula una sola función (`fvmm.features.features`), usada tanto para entrenar como para
predecir en vivo.

| Grupo | Variables |
|---|---|
| historial de valores | ln(valor); el cambio logarítmico de las tres últimas actualizaciones; días entre las dos últimas; número de actualizaciones en los últimos tres años; distancia por debajo del máximo de tres años; mes de la última actualización |
| calendario | días desde la última actualización; mes actual |
| jugador | edad; posición (portero, defensa, centrocampista, delantero) |
| atención | visitas diarias al artículo del jugador en la Wikipedia en inglés: el nivel habitual en el año previo a la última actualización, la atención en relación con el valor y, desde la última actualización: la razón respecto al nivel habitual, los últimos 30 y 7 días, la tendencia, el mayor pico de 7 días, cuántos días fueron pico y hace cuánto fue el pico |

Se dejan fuera a propósito las cosas que un sistema en vivo no puede saber: la fecha de la próxima actualización,
si el jugador cambiará de club en esa actualización y agregados por club que no están disponibles en tiempo real.

Las visitas siguen a Moat et al. (2013), que encontraron que la atención a artículos financieros de Wikipedia se
movía antes que las cotizaciones bursátiles. Aquí la atención hace las veces de noticia: una racha de buenos
partidos, una lesión, rumores de traspaso.

### Modelo

Árboles de regresión con gradient boosting (XGBoost; Chen y Guestrin 2016): 350 árboles, profundidad 4, tasa de
aprendizaje 0,04, submuestreo de filas 0,8, de columnas 0,5, peso mínimo por hoja 30, penalización L2 de 5. Se
entrenan dos modelos: uno con las variables de visitas y otro sin ellas (para jugadores sin artículo o sin
historial suficiente de visitas). En ejecución, los árboles se evalúan con un recorrido de 60 líneas en Python puro
(`fvmm.trees`), que coincide con xgboost hasta 3e-7.

### Evaluación

Año a año: para evaluar un año se entrena solo con intervalos que terminaron antes del 1 de enero de ese año.
Medidas, ponderadas como arriba:

- **menos error**: 1 − Σ|y − ŷ| / Σ|y|, la reducción del error absoluto frente a predecir "sin cambio";
- **R²** frente a la misma referencia;
- **dirección**: la proporción de intervalos con cambio cuyo signo se predijo bien.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/accuracy-es-dark.svg">
  <img alt="Menos error absoluto que sin cambio, solo historial de valores frente a historial más atención en Wikipedia, para jugadores de al menos 10 M€ y 50 M€, años de prueba 2019-2026 y 2024-2026; las cifras están en la tabla de abajo" src="figures/accuracy-es-light.svg">
</picture>

Los mismos resultados con R² y dirección (años de prueba 2019 a 2026):

| Jugadores | Años de prueba | Modelo | Menos error | R² | Dirección |
|---|---|---|---|---|---|
| ≥ 10 M€ | 2019-2026 | solo valores | 7,8 % | 0,20 | 73,1 % |
| ≥ 10 M€ | 2019-2026 | con visitas | 11,3 % | 0,25 | 75,3 % |
| ≥ 10 M€ | 2024-2026 | solo valores | 12,5 % | 0,28 | 77,4 % |
| ≥ 10 M€ | 2024-2026 | con visitas | 16,3 % | 0,33 | 79,8 % |
| ≥ 50 M€ | 2019-2026 | solo valores | −0,2 % | 0,10 | 69,8 % |
| ≥ 50 M€ | 2019-2026 | con visitas | 4,3 % | 0,16 | 73,3 % |
| ≥ 50 M€ | 2024-2026 | solo valores | 4,2 % | 0,17 | 74,1 % |
| ≥ 50 M€ | 2024-2026 | con visitas | 10,4 % | 0,25 | 78,1 % |

La correlación de Pearson entre predicción y cambio realizado, un punto por intervalo, es 0,50 para jugadores
≥ 10 M€ (0,58 desde 2024) y 0,44 para jugadores ≥ 50 M€ (0,52 desde 2024). Es mínima en 2020 (0,29 y 0,15), cuando
las tasaciones se recortaron en bloque, y es positiva en el 99 % de los cortes mensuales.

Lo que dicen los números:

- **Funciona mejor con jugadores de precio medio.** Los más caros se revisan más despacio y de forma menos
  previsible. Desde 2024 el modelo también es útil por encima de 50 M€, pero la mejora es menor.
- **Pierde fuerza con el tiempo desde la última tasación.** La mejora en el error es del 10-14 % hasta cuatro meses
  después de una actualización y casi nula después (1,6 % entre 120 y 240 días), porque las variables más
  informativas describen la última actualización. Los huecos largos son además cuando se acerca una gran revisión.
- **Las variables más importantes** (proporción de la ganancia total de las divisiones, modelo con visitas) son el
  último cambio (35 %), la edad (16 %), la distancia al máximo reciente (12 %) y las visitas de los últimos 30 días
  (8 %). El último cambio tiene inercia: las tasaciones que subieron tienden a seguir subiendo en la siguiente.
- **Atenuar ayuda con los jugadores caros.** Usando referencia × e^(k ŷ) en lugar de la predicción completa, el
  mejor k es aproximadamente 0,9 para todos los jugadores y 0,7 por encima de 50 M€. El parámetro de confianza
  (trust) de un estilo cumple esa función (§3).
- **Tamaño.** Desde 2024, la mitad de las predicciones están entre −10 % y +4 %, el 90 % entre −18 % y +17 %.
- **Estacionalidad.** En invierno el modelo se inclina a la baja más que el resultado: de media unos 2 puntos más
  negativo que lo realizado, como mucho 4,3 puntos (2021-2026). No conviene fiarse del signo de las predicciones
  pequeñas.

En pruebas aparte, añadir datos de partidos (minutos jugados, titularidades) sobre estas variables redujo el error
bastante más. No se incluye porque los datos de partidos con los que probamos no pueden usarse con fines
comerciales. La información de lesiones aportó poco una vez conocido el tiempo de juego.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/decay-es-dark.svg">
  <img alt="Menos error que sin cambio según los días desde la última tasación: 10,1 % con menos de 30 días, 14,2 % entre 30 y 60, 12,7 % entre 60 y 120, 1,6 % entre 120 y 240" src="figures/decay-es-light.svg">
</picture>

### De la predicción a las cotizaciones

`fvmm.predict` escribe una predicción por símbolo cada hora. El creador de mercado la lee mediante
`fvmm.feed.FairFeed`, que:

- limita la predicción a ±8 %;
- solo la usa si se hizo para la tasación vigente (si no, acaba de publicarse una nueva y la siguiente predicción
  horaria la recogerá);
- la introduce de forma lineal durante los primeros 7 días tras una tasación, porque el modelo solo se entrenó con
  días a partir del 7, y justo después de una revisión el precio debe quedarse en el nuevo valor;
- la reduce linealmente a 0 en 12 horas cuando tiene más de 36 horas de antigüedad.

## 3. Modelo de cotización

> [!NOTE]
> **En una línea:** el centro avanza hacia la creencia bajo tres límites estrictos, el inventario desplaza todas
> las cotizaciones y cada paso hace una sola acción solo-pasiva.

### Creencia y precio central

Un estilo tiene una creencia sobre dónde debería estar el precio:

    creencia = ln(referencia) + trust · m + o + momentum · r30 + glide

donde m es la predicción (limitada y gradual), o una opinión propia (un proceso de Ornstein-Uhlenbeck de media
cero; desactivada en el creador de mercado real), r30 el cambio logarítmico del precio de marca en los últimos 30
minutos limitado a ±3 %, y glide un término que deja que el precio pase poco a poco de donde empieza a la creencia
(una diferencia que se reduce con una vida media, 12 horas por defecto).

El precio central avanza hacia la creencia una fracción 1 − e^(−ln2·dt/react) en cada paso, siendo react la vida
media de reacción del estilo. Cada paso respeta tres límites estrictos:

- **velocidad**: dentro de cualquier ventana igual a la ventana de observación del cortacircuitos del mercado
  (600 s en nuestro mercado), el centro se mueve como mucho la mitad del menor entre la banda de límite de precios y
  el umbral del cortacircuitos (10 % con una banda del 20 % y un umbral del 30 %). Se limita el total de la ventana,
  no cada paso, de modo que el ruido no se recorta y la deriva sí;
- **banda**: dentro de ±banda de la referencia se queda dentro; si la referencia salta y lo deja fuera, solo puede
  moverse hacia dentro;
- **adelanto**: nunca va más de un 3 % por delante del precio de marca. Si una orden grande de otro participante
  frena la marca, el centro espera a que se la lleven en lugar de escaparse.

Tras una gran revisión, la vida media de reacción baja a 10 minutos como mucho hasta que el centro está a menos de
un 0,3 % de la nueva creencia. El límite de velocidad sigue vigente: en el simulador, una revisión de +20 % lleva
10 puntos hechos a los 10 minutos, 15 a los 20 y queda a menos de un 0,3 % hacia los 50 (panel derecho de la figura
de §4).

### Inventario

Con un nocional de posición q (positivo si se está largo), un límite blando S y un límite duro H (múltiplos de la
unidad de profundidad D):

    centro de cotización = centro · exp(−skew · clamp(q / S, −H/S, H/S))

así que cada límite blando de inventario desplaza todas las cotizaciones `skew` puntos básicos en contra de la
posición, hasta el límite duro. Por encima del 70 % de H, el lado que aumentaría la posición se cotiza `wide_bps`
más lejos; al llegar a H se retira.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/skew-es-dark.svg">
  <img alt="Desplazamiento del centro de cotización según el inventario, estilo Model: una recta de +150 pb en -2,5 D a -150 pb en +2,5 D, plana más allá; las líneas discontinuas marcan el 70 % del límite duro, donde el lado que suma se cotiza más lejos, y el límite duro, donde se retira" src="figures/skew-es-light.svg">
</picture>

Es el precio de reserva de Avellaneda y Stoikov (2008), r = s − q γ σ² (T − t), con el término de horizonte
sustituido por una constante, como en la aproximación de horizonte infinito de Guéant, Lehalle y Fernandez-Tapia
(2013) y Guéant (2017). La constante se fija según el rango de inventario que estamos dispuestos a mantener y no
según una estimación de la aversión al riesgo: en la práctica el sesgo teórico puede ser demasiado fuerte. Un
backtest abierto de GLFT con datos reales de mercado lo encontró demasiado fuerte y lo multiplicó por 0,05
(documentación de hftbacktest). El medio diferencial (half spread) es un parámetro fijo por estilo. En la descomposición de Glosten y
Harris (1988) tiene que pagar el procesamiento de órdenes, el inventario y la selección adversa; aquí esta última
importa sobre todo en torno a las revisiones.

### Escalera y sustitución de órdenes

Cada lado tiene unos pocos niveles (medio diferencial más un salto por nivel). El número de niveles y la
profundidad total de cada lado (entre 1,2 y 3 veces D) se vuelven a sortear cada 3 a 15 minutos, el primer nivel
lleva el 35-60 % y cada orden nueva se desplaza hacia fuera una fracción aleatoria del salto entre niveles. Una
escalera fija y regular es fácil de leer; una que varía no lo es, y sigue manteniendo D en ambos lados.

Cada decisión (`fvmm.quoting.decide`) devuelve una sola acción, por este orden de prioridad:

1. cancelar órdenes en el lado equivocado del centro de cotización (rellenando en el mismo paso el nivel vacío más
   interior);
2. cancelar órdenes sobrantes, incluidos niveles que ya no existen en la forma actual;
3. cancelar órdenes muy fuera de la escalera (el lado que quedó atrás tras un salto de la referencia);
4. ajustar una orden mucho mayor que su nivel;
5. rellenar los niveles que faltan del lado más fino (con más prisa cuando un lado tiene menos de 1,1 D);
6. sustituir la orden más alejada de su objetivo, o la más antigua.

Las órdenes nuevas se colocan antes de cancelar las que sustituyen, así que la profundidad nunca baja. Todo precio
pasa un control solo-pasivo: una orden que tocaría una orden contraria propia no se envía (esas órdenes se cancelan
antes), y una que tocaría la orden de cualquier otro se mueve detrás del mejor nivel.

### Estilos

`fvmm.quoting.STYLES` define seis estilos. El creador de mercado real usa uno de ellos con el término de opinión a
cero; los seis juntos son lo que el simulador de varios estilos pone en un mismo libro.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/styles-es-dark.svg">
  <img alt="Seis estilos por vida media de reacción y confianza: Fast 10 min y 0,9, Trend 15 min y 0,5, Mood 20 min y 0,75, Model 60 min y 0,75, Contrarian 120 min y 0,6, Anchor 240 min y 0,3" src="figures/styles-es-light.svg">
</picture>

| Estilo | trust | opinión (pb / vida media min) | reacción (min) | momentum | medio diferencial (pb) | niveles | parte de D | límites S / H (×D) | skew (pb) |
|---|---|---|---|---|---|---|---|---|---|
| Anchor (ancla) | 0,3 | 20 / 360 | 240 | – | 35 | 3-5 | 1,2 | 1,5 / 3,0 | 80 |
| Model (modelo) | 0,75 | 30 / 180 | 60 | – | 20 | 3-5 | 1,0 | 1,0 / 2,5 | 60 |
| Fast (rápido) | 0,9 | 40 / 60 | 10 | – | 10 | 2-4 | 0,8 | 0,6 / 1,5 | 50 |
| Trend (tendencia) | 0,5 | 30 / 60 | 15 | +0,8 | 15 | 2-4 | 0,6 | 0,5 / 1,2 | 60 |
| Contrarian (contrario) | 0,6 | 20 / 240 | 120 | −0,5 | 30 | 3-5 | 1,0 | 1,5 / 3,0 | 80 |
| Mood (ánimo) | 0,75 | 150 / 90 | 20 | +0,3 | 15 | 2-4 | 0,6 | 0,5 / 1,2 | 60 |

Mesas de creación de mercado que difieren en información, horizonte y apetito de riesgo son una forma habitual de
modelar un mercado (modelos de agentes heterogéneos en la tradición de Kyle 1985 y Glosten y Milgrom 1985; el
tratamiento de varios creadores de mercado en Cartea, Jaimungal y Penalva 2015). Aquí los estilos responden además
a una pregunta práctica: ¿cómo se comportan las reglas de inventario cuando otros creadores de mercado no piensan
como nosotros?

## 4. Simulación

> [!NOTE]
> **Resultado:** todas las restricciones se cumplen en todas las ejecuciones. Prueban mecánica, no rentabilidad.

### Prueba de estrés (`fvmm.sim.stress`)

Un solo precio central cotiza en un libro ficticio con tomadores externos agresivos (dos por minuto, hasta 1,2 D
cada vez) y otros participantes que dejan órdenes pequeñas dentro de nuestro diferencial. La marca sigue la regla
de banda de impacto que usan muchos mercados: la marca anterior acotada entre el precio de impacto comprador y el
vendedor para una profundidad D, con un movimiento máximo del 2 % por muestra de un segundo. La prueba falla si se
incumple alguna de estas condiciones:

- ninguna de nuestras órdenes se ejecutaría al llegar;
- el centro se queda dentro de la banda y, en cualquier ventana de 600 s, se mueve como mucho el límite de
  velocidad;
- la marca se mueve menos que el umbral del cortacircuitos (30 %) en cualquier ventana de 600 s;
- ambos lados tienen al menos D de nuestra profundidad al menos el 90 % del tiempo.

El centro puede ser el de valor justo o un paseo aleatorio con deriva, agrupamiento de volatilidad y colas gruesas
(`fvmm.sim.walk`), que no contiene información y sirve para forzar la maquinaria de cotización.

Resultados (24 horas simuladas, D = 100.000, cuatro semillas en cada caso, `--seeds 4`):

| Centro | Restricciones | Velocidad máxima / límite | Mayor movimiento de la marca en 600 s | Ambos lados ≥ D | Rectitud horaria | Rango diario mediano |
|---|---|---|---|---|---|---|
| paseo aleatorio | todas se cumplen | 0,41 | 3,9 % | 92-93 % | 0,13 | 20 % |
| valor justo, pronóstico −7 % | todas se cumplen | 0,11 | 2,1 % | 93 % | 0,12 | 7 % |

La rectitud horaria es |movimiento neto de la hora| / Σ|movimientos de 1 minuto| de una cinta sintética muestreada en
torno al centro de cotización (1 es una línea recta); a escala de minutos, ambos centros parecen un paseo aleatorio;
el centro de valor justo va hacia el pronóstico (mínimo entre −6 % y −7 % según la semilla) a una décima parte del
límite de velocidad, más o menos.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/paths-es-dark.svg">
  <img alt="Trayectorias simuladas. Izquierda: con un pronóstico de -7 % el precio central baja a cerca de -5 % en tres horas. Derecha: tras una revisión de +20 % el centro sube 10 puntos en 10 minutos y alcanza la nueva referencia en una hora más o menos; la marca lo sigue" src="figures/paths-es-light.svg">
</picture>

### Mercado de varios estilos (`fvmm.sim.multi`)

Los seis estilos cotizan en un mismo libro. Los tomadores externos llegan al azar (0,5 por minuto por defecto).
Una oscilación común del mercado (dos procesos de Ornstein-Uhlenbeck: 2 % con vida media de 4 horas y 0,8 % con
vida media de 10 minutos) sustituye al flujo de órdenes que mueve un mercado real: todas las mesas la ven, pero cada
una sigue la parte lenta a su ritmo, así que las creencias se separan, las cotizaciones se cruzan y las mesas toman
órdenes de las otras cuando la diferencia supera su umbral. Un cruce opcional de compensación (cada 20-30 s, la mesa
más larga vende el lote mínimo a la más corta dentro del diferencial) es un recurso de modelización para estudiar la
compensación de inventario dentro de un mercado simulado. No tiene equivalente en el creador de mercado real.

Resultados (`python -m fvmm.sim.multi --hours 30 --seeds 4`: seis estilos, pronóstico −7 %, 0,5 tomadores
externos por minuto, D = 100.000):

- el libro mantiene D en ambos lados prácticamente todo el tiempo;
- las mesas toman órdenes de las otras unas 80 veces por hora, además de unos 140 cruces de compensación y 60
  operaciones externas;
- la marca se asienta cerca de la creencia ponderada por participación (−4,6 % frente a una creencia de −4,2 %),
  con un rango diario mediano del 9 %, una desviación típica de 1 minuto de 32 pb y un movimiento máximo en 10
  minutos del 2,7 %;
- los inventarios se quedan, en el peor caso, cerca de sus límites duros (máximo 3,5 D para Anchor, cuyo límite
  duro es 3 D: los tomadores externos pueden ejecutar órdenes que ya estaban en el libro antes de llegar al
  límite);
- el resultado es −0,07 D para Anchor, que es el que menos confía en el pronóstico y acaba dando liquidez a los
  demás mientras el precio va hacia el pronóstico, y entre +0,06 y +0,12 D para los otros estilos.

Estas cifras describen la mecánica del simulador, no lo que ganaría un creador de mercado en un mercado real.

## 5. El creador de mercado real

> [!IMPORTANT]
> **Solo-pasivo · una cuenta · sin movimiento artificial.**

`fvmm.live.maker` usa un estilo por símbolo en una cuenta:

- cada 3-5 s: lee las órdenes abiertas y el libro, avanza el centro, calcula el centro de cotización y hace una
  acción;
- cada 5 s: lee la marca; si se queda a más de un 15 % del centro de cotización durante dos minutos, cancela todo
  en ese símbolo y deja de cotizarlo;
- cada 10 s: lee la posición; cada 60 s: lee el precio de referencia y su fecha (una fecha nueva es una gran
  revisión);
- las sustituciones rutinarias tienen un presupuesto (20 por minuto por defecto); rellenar niveles que faltan, no.

Lo que no hace: enviar órdenes IOC o de mercado, operar consigo mismo o con otras cuentas que controle, tomar
liquidez ni añadir movimiento artificial (ni paseo aleatorio, ni ruido de opinión, ni oscilación común, ni cruces).
Al salir cancela todas sus órdenes y comprueba que no quede ninguna.

La interfaz de mercado tiene ocho métodos: `symbol`, `book`, `mark`, `reference`, `open_orders`, `position`,
`place_limit`, `cancel`. `TickTakaVenue` los implementa sobre la API pública para creadores de mercado de
tick-taka.com (peticiones firmadas con HMAC-SHA256, vea `fvmm/live/client.py`); `DryRunVenue` lee datos públicos y
guarda las órdenes en memoria; los tests usan un mercado en memoria con tomadores aleatorios para comprobar las
reglas de solo-pasivo y de no operar consigo mismo.

## 6. Datos de entrenamiento

`fvmm.train DATA_DIR OUT_DIR` lee tres archivos CSV (UTF-8, con cabecera):

| Archivo | Columnas | Notas |
|---|---|---|
| `values.csv` | `player_id,date,value_eur` | cada tasación publicada; fecha en formato AAAA-MM-DD |
| `players.csv` | `player_id,birthday,position` | posición como G/D/M/F o un nombre en inglés como Goalkeeper, Centre-Back, Defensive Midfield, Left Winger |
| `pageviews.csv` | `player_id,date,views` | opcional; visitas diarias al artículo del jugador en la Wikipedia en inglés (API REST de Wikimedia, `per-article/en.wikipedia/all-access/user`) |

Escribe `model_base.json`, `model_news.json` (si hay visitas) y `eval.txt` con las tablas de la evaluación año a
año. `examples/make_synthetic_data.py` escribe un conjunto de datos inventado en este formato para poder ejecutar
todo el proceso; sus resultados no significan nada.

Necesita el derecho a usar el historial de tasaciones con el que entrene. Existen conjuntos de datos abiertos de
fútbol (por ejemplo el proyecto `transfermarkt-datasets`); revise la licencia y las condiciones de la fuente
original antes de usar uno.

## 7. Limitaciones

- El pronóstico es débil para los jugadores más caros y para los huecos largos desde la última tasación,
  justamente donde una gran revisión es más probable.
- El modelo ve la atención, no su signo: un pico de visitas puede ser un hat-trick o una lesión.
- Se entrena un único modelo para todas las posiciones y ligas; la práctica de tasación varía entre mercados.
- Los simuladores valen lo que valen sus operadores externos, que son aleatorios. Prueban mecánica y
  restricciones, no rentabilidad.
- El control solo-pasivo se aplica contra el libro leído por última vez; en un mercado rápido una orden nueva
  todavía puede ejecutarse contra una orden que llegó entretanto (en mercados sin opción post-only, la orden opera
  entonces como tomadora).

<sub>Figuras: `python docs/figures/make_figures.py`.</sub>

## 8. Referencias

Las referencias son las mismas que en la [versión en inglés](methods.md#8-references).

Creación de mercado y microestructura

- Avellaneda, M., y Stoikov, S. (2008). High-frequency trading in a limit order book. *Quantitative Finance*
  8(3), 217-224.
- Cartea, Á., Jaimungal, S., y Penalva, J. (2015). *Algorithmic and High-Frequency Trading*. Cambridge University
  Press.
- Cont, R., Kukanov, A., y Stoikov, S. (2014). The price impact of order book events. *Journal of Financial
  Econometrics* 12(1), 47-88.
- Glosten, L. R., y Harris, L. E. (1988). Estimating the components of the bid/ask spread. *Journal of Financial
  Economics* 21(1), 123-142.
- Glosten, L. R., y Milgrom, P. R. (1985). Bid, ask and transaction prices in a specialist market with
  heterogeneously informed traders. *Journal of Financial Economics* 14(1), 71-100.
- Guéant, O. (2017). Optimal market making. *Applied Mathematical Finance* 24(2), 112-154. arXiv:1605.01862.
- Guéant, O., Lehalle, C.-A., y Fernandez-Tapia, J. (2013). Dealing with the inventory risk: a solution to the
  market making problem. *Mathematics and Financial Economics* 7(4), 477-507. arXiv:1105.3115.
- Ho, T., y Stoll, H. R. (1981). Optimal dealer pricing under transactions and return uncertainty. *Journal of
  Financial Economics* 9(1), 47-73.
- Kyle, A. S. (1985). Continuous auctions and insider trading. *Econometrica* 53(6), 1315-1335.
- Stoikov, S. (2018). The micro-price: a high-frequency estimator of future prices. *Quantitative Finance* 18(12),
  1959-1966.
- Documentación de hftbacktest. Tutorial "Guéant-Lehalle-Fernandez-Tapia market making model and grid trading",
  https://hftbacktest.readthedocs.io/en/latest/tutorials/GLFT%20Market%20Making%20Model%20and%20Grid%20Trading.html

Valores de mercado en el fútbol

- Herm, S., Callsen-Bracker, H.-M., y Kreis, H. (2014). When the crowd evaluates soccer players' market values:
  accuracy and evaluation attributes of an online community. *Sport Management Review* 17(4), 484-492.
- Müller, O., Simons, A., y Weinmann, M. (2017). Beyond crowd judgments: data-driven estimation of market value in
  association football. *European Journal of Operational Research* 263(2), 611-624.
- Peeters, T. (2018). Testing the wisdom of crowds in the field: Transfermarkt valuations and international soccer
  results. *International Journal of Forecasting* 34(1), 17-29.

Datos de atención y modelos

- Chen, T., y Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD
  International Conference on Knowledge Discovery and Data Mining*, 785-794. doi:10.1145/2939672.2939785.
- Moat, H. S., Curme, C., Avakian, A., Kenett, D. Y., Stanley, H. E., y Preis, T. (2013). Quantifying Wikipedia
  usage patterns before stock market moves. *Scientific Reports* 3, 1801.
- Wikimedia Foundation. Documentación de la Analytics API, https://doc.wikimedia.org/analytics-api/. Los datos de
  visitas están disponibles bajo CC0: https://dumps.wikimedia.org/other/pageviews/readme.html
- Wikimedia Foundation. Política de User-Agent,
  https://foundation.wikimedia.org/wiki/Policy:Wikimedia_Foundation_User-Agent_Policy
