# LUCIA — Agente conversacional local (híbrido: plantillas + texto libre)

Interfaz tipo ChatGPT que corre **100% en tu máquina**, sin llamadas a APIs
externas. Usa tu propia base SQLite (`lucia.db`, con 50,000 palabras
es/en/fr/de/zh, intents, ejemplos, plantillas de respuesta y memorias) para:

1. **Detectar la intención** de cada mensaje (motor propio, sin LLM).
2. **Responder**:
   - Si tienes [Ollama](https://ollama.com) corriendo con un modelo local →
     responde con **texto libre**, generado en tiempo real, usando como
     contexto la intención detectada, tu historial de conversación y las
     **memorias guardadas sobre ti** en la base de datos.
   - Si no hay ningún modelo local disponible → cae automáticamente al
     **modo plantilla** (elige una respuesta predefinida de
     `response_templates`), igual que la versión anterior.
3. **Aprender**: cada 👍/👎 ajusta `success_score` de la plantilla usada
   (si aplica) y `base_confidence` de la intención detectada, y queda
   registrado en `learning_events`.
4. **Recordar**: si escribes algo como "me llamo Arturo", "vivo en
   Madrid" o "prefiero Python", LUCIA lo detecta y lo guarda en la tabla
   `memories` — la próxima vez que uses el modo texto libre, esa
   información se incluye automáticamente en el contexto que recibe el
   modelo, para que te responda con eso en cuenta.

## Requisitos

- Python 3.9+
- (Opcional, para texto libre) [Ollama](https://ollama.com) instalado y
  al menos un modelo descargado. Sin esto, LUCIA funciona igual pero solo
  en modo plantilla.
- (Opcional, para chino) `jieba`, ya en `requirements.txt` — segmenta
  frases en chino en palabras reales. Si no se instala, LUCIA sigue
  funcionando con chino pero separa carácter por carácter en vez de por
  palabra (peor matching de intención, pero no se rompe nada).

## Instalación y arranque

```bash
cd lucia_app
python3 -m venv venv
source venv/bin/activate        # En Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Abre tu navegador en **http://127.0.0.1:5000**

### Activar el modo texto libre (opcional)

```bash
# 1. Instala Ollama: https://ollama.com/download
# 2. Descarga un modelo (elige el que te quepa en RAM; 3B-8B va bien en CPU)
ollama pull llama3.2

# 3. Ollama normalmente ya queda corriendo como servicio en localhost:11434.
#    Si no, arráncalo manualmente:
ollama serve
```

Con Ollama corriendo, reinicia `python app.py` (o simplemente refresca el
navegador) — LUCIA detecta el modelo automáticamente en cada mensaje vía
`/api/engine-status` y cambia a texto libre sin que tengas que tocar nada.
Si quieres forzar otro modelo:

```bash
export LUCIA_MODEL="mistral"      # o el nombre que hayas descargado con ollama pull
python app.py
```

## Cómo funciona el motor híbrido (`app.py` + `llm_engine.py`)

1. **Detección de intención** (`app.py::detect_intent`, sin cambios):
   normaliza el mensaje y lo compara contra `intent_examples` con
   similitud de tokens ponderada por `frequency_score` del vocabulario.
   Esto corre siempre, tanto para elegir plantilla como para pasarle
   contexto al modelo de texto libre.
2. **`llm_engine.check_ollama()`**: hace un ping rápido (2s de timeout) a
   `http://127.0.0.1:11434/api/tags`. Si no responde, todo cae al modo
   plantilla sin errores ni demoras largas.
3. **`llm_engine.build_context()`**: arma un bloque de texto con las
   memorias del usuario, la intención detectada y el historial reciente
   (últimos 8 mensajes) de la conversación.
4. **`llm_engine.generate_llm_reply()`**: llama a `POST /api/chat` de
   Ollama con ese contexto + tu mensaje, y devuelve el texto generado.
5. **`llm_engine.extract_memories()` / `save_memories()`**: expresiones
   regulares simples (nombre, ubicación, preferencia, ocupación) que
   detectan datos personales en el mensaje del usuario y los guardan (o
   actualizan, subiendo su `confidence`) en la tabla `memories`.
6. Cada respuesta en el chat muestra una etiqueta indicando si vino de
   **texto libre (IA local)** o de **plantilla**, y la intención detectada.

## Estructura

```
lucia_app/
├── app.py                 # backend Flask (motor NLU + API + servidor)
├── llm_engine.py            # motor de texto libre (Ollama) + extracción de memorias
├── lucia.db                # tu base SQLite (50,000 vocab es/en/fr/de/zh, intents, memories, etc.)
├── requirements.txt
├── templates/
│   └── index.html          # shell de la interfaz
└── static/
    ├── css/style.css       # tema oscuro, acento esmeralda
    └── js/app.js           # lógica de chat, sidebar, feedback, estado del motor
```

## Limitaciones honestas

- **Sin Ollama**: solo hay 15 intents / 55 ejemplos / 30 plantillas
  sembradas — fuera de esos temas responde con un mensaje de fallback
  pidiendo más contexto. Puedes ampliar `intents`, `intent_examples` y
  `response_templates` directamente en `lucia.db`.
- **Con Ollama**: la calidad de la respuesta depende del modelo que
  descargues (un modelo de 3B en CPU responde más lento y con menos
  matices que uno de 8B+ con GPU). La primera respuesta de cada sesión
  puede tardar varios segundos mientras el modelo se carga en memoria.
- El feedback (👍/👎) sobre respuestas en modo texto libre **no
  reentrena el modelo** (eso requeriría fine-tuning, fuera del alcance de
  correr algo así en local) — solo ajusta qué tanto confía el
  clasificador de intención en esa categoría para el futuro, y se
  registra en `learning_events` para que quede trazabilidad.
- La extracción de memorias es por patrones simples (regex), no NLP
  avanzado — cubre frases directas en español, inglés, francés, alemán y
  chino (ej. "me llamo X" / "my name is X" / "je m'appelle X" /
  "ich heiße X" / "我叫X"), no todas las formas posibles de decir lo mismo.
- **Sobre francés, alemán y chino**: el vocabulario (10,000 palabras cada
  uno) ya está en la base y se usa en el matching de intención y en la
  extracción de memorias. Pero los 15 `intents` / 55 `intent_examples` /
  30 `response_templates` siguen sembrados solo en español — en modo
  plantilla, un mensaje en esos idiomas puede matchear una intención (por
  palabras compartidas o cognados) pero la respuesta te llegará en
  español. Para conversar de verdad en esos idiomas necesitas el modo
  texto libre (Ollama), que sí responde en el idioma en que le escribas.
- **Nota técnica sobre el chino**: al no usar espacios entre palabras, el
  motor de tokenización detecta caracteres CJK y cambia automáticamente a
  segmentación con `jieba` (o carácter por carácter si `jieba` no está
  instalado). Esto también obligó a corregir `normalize()`, que antes
  eliminaba cualquier carácter no latino — ahora conserva Unicode
  correctamente para todos los idiomas.
