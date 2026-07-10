"""
LUCIA - Motor de texto libre (LLM local vía Ollama)

Este módulo NO reemplaza el motor de plantillas: lo complementa.
- Si hay un modelo corriendo en Ollama (http://localhost:11434), la
  respuesta se GENERA como texto libre, usando la base de datos como
  contexto: intención detectada, memorias guardadas del usuario,
  historial reciente de la conversación y estadísticas de vocabulario.
- Si Ollama no está disponible, la función devuelve None y app.py cae
  automáticamente al motor de plantillas (fallback seguro).

Nada de esto sale de tu máquina: Ollama sirve el modelo en localhost,
sin llamadas a APIs externas.
"""

import json
import os
import re
import urllib.error
import urllib.request

OLLAMA_HOST = os.environ.get("LUCIA_OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("LUCIA_MODEL", "llama3.2")
REQUEST_TIMEOUT = 30  # segundos, la primera respuesta de un modelo puede tardar

SYSTEM_PROMPT = """Eres LUCIA, un agente conversacional local (corres en la máquina del usuario, sin conexión a servicios externos).
Respondes en el mismo idioma en el que te escriben (español, inglés, francés, alemán o chino).
Tono: claro, directo, útil, sin relleno innecesario.
Tienes acceso a una base de datos local con memorias que el usuario te ha confiado — úsalas para personalizar tu respuesta, pero no las repitas de forma forzada si no vienen al caso.
Si no sabes algo con certeza, dilo en vez de inventar."""


def check_ollama():
    """True si Ollama está corriendo y accesible en localhost."""
    try:
        req = urllib.request.Request(f"{OLLAMA_HOST}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=2) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError, TimeoutError):
        return False


def list_local_models():
    try:
        req = urllib.request.Request(f"{OLLAMA_HOST}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return [m["name"] for m in data.get("models", [])]
    except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError):
        return []


# --------------------------------------------------------------------------
# Extracción de memorias desde el mensaje del usuario
# --------------------------------------------------------------------------

MEMORY_PATTERNS = [
    ("nombre", re.compile(r"\bme llamo ([a-záéíóúñ\s]{2,30}?)(?:[.,!?]|$)", re.IGNORECASE)),
    ("nombre", re.compile(r"\bmi nombre es ([a-záéíóúñ\s]{2,30}?)(?:[.,!?]|$)", re.IGNORECASE)),
    ("nombre", re.compile(r"\bmy name is ([a-z\s]{2,30}?)(?:[.,!?]|$)", re.IGNORECASE)),
    ("nombre", re.compile(r"\bje m'appelle ([a-zàâäéèêëïîôöùûüç\s]{2,30}?)(?:[.,!?]|$)", re.IGNORECASE)),
    ("nombre", re.compile(r"\bich hei(?:ß|ss)e ([a-zäöüß\s]{2,30}?)(?:[.,!?]|$)", re.IGNORECASE)),
    ("nombre", re.compile(r"\bmein name ist ([a-zäöüß\s]{2,30}?)(?:[.,!?]|$)", re.IGNORECASE)),
    ("nombre", re.compile(r"我叫([^\s,，。.!?！？]{1,15})")),
    ("nombre", re.compile(r"我的名字是([^\s,，。.!?！？]{1,15})")),
    ("ubicacion", re.compile(r"\bvivo en ([a-záéíóúñ\s]{2,40}?)(?:[.,!?]|$)", re.IGNORECASE)),
    ("ubicacion", re.compile(r"\bi live in ([a-z\s]{2,40}?)(?:[.,!?]|$)", re.IGNORECASE)),
    ("ubicacion", re.compile(r"\bj'habite (?:à|a|en) ([a-zàâäéèêëïîôöùûüç\s]{2,40}?)(?:[.,!?]|$)", re.IGNORECASE)),
    ("ubicacion", re.compile(r"\bich wohne in ([a-zäöüß\s]{2,40}?)(?:[.,!?]|$)", re.IGNORECASE)),
    ("ubicacion", re.compile(r"\bich lebe in ([a-zäöüß\s]{2,40}?)(?:[.,!?]|$)", re.IGNORECASE)),
    ("ubicacion", re.compile(r"我住在([^\s,，。.!?！？]{1,20})")),
    ("preferencia", re.compile(r"\bprefiero ([a-záéíóúñ0-9\s]{2,60}?)(?:[.,!?]|$)", re.IGNORECASE)),
    ("preferencia", re.compile(r"\bi prefer ([a-z0-9\s]{2,60}?)(?:[.,!?]|$)", re.IGNORECASE)),
    ("preferencia", re.compile(r"\bje pr[ée]f[èe]re ([a-zàâäéèêëïîôöùûüç0-9\s]{2,60}?)(?:[.,!?]|$)", re.IGNORECASE)),
    ("preferencia", re.compile(r"\bich bevorzuge ([a-zäöüß0-9\s]{2,60}?)(?:[.,!?]|$)", re.IGNORECASE)),
    ("preferencia", re.compile(r"\bich mag lieber ([a-zäöüß0-9\s]{2,60}?)(?:[.,!?]|$)", re.IGNORECASE)),
    ("preferencia", re.compile(r"我更喜欢([^\s,，。.!?！？]{1,30})")),
    ("preferencia", re.compile(r"我喜欢([^\s,，。.!?！？]{1,30})")),
    ("ocupacion", re.compile(r"\btrabajo (?:como|en) ([a-záéíóúñ\s]{2,40}?)(?:[.,!?]|$)", re.IGNORECASE)),
    ("ocupacion", re.compile(r"\bje travaille (?:comme|chez) ([a-zàâäéèêëïîôöùûüç\s]{2,40}?)(?:[.,!?]|$)", re.IGNORECASE)),
    ("ocupacion", re.compile(r"\bich arbeite (?:als|bei) ([a-zäöüß\s]{2,40}?)(?:[.,!?]|$)", re.IGNORECASE)),
    ("ocupacion", re.compile(r"我是(?:一名|一个)?([^\s,，。.!?！？]{1,20})")),
]


def extract_memories(message):
    """Devuelve lista de (memory_type, key, value) detectados en el mensaje."""
    found = []
    for mem_type, pattern in MEMORY_PATTERNS:
        m = pattern.search(message)
        if m:
            value = m.group(1).strip()
            if value:
                found.append((mem_type, mem_type, value))
    return found


def save_memories(db, user_profile_id, message, source_message_id, now_iso):
    detected = extract_memories(message)
    for mem_type, key, value in detected:
        existing = db.execute(
            "SELECT id FROM memories WHERE user_profile_id = ? AND memory_type = ? AND key = ?",
            (user_profile_id, mem_type, key),
        ).fetchone()
        if existing:
            db.execute(
                "UPDATE memories SET value = ?, confidence = MIN(1.0, confidence + 0.1), "
                "source_message_id = ?, updated_at = ? WHERE id = ?",
                (value, source_message_id, now_iso, existing["id"]),
            )
        else:
            db.execute(
                "INSERT INTO memories (user_profile_id, memory_type, key, value, confidence, "
                "source_message_id, created_at, updated_at) VALUES (?, ?, ?, ?, 0.7, ?, ?, ?)",
                (user_profile_id, mem_type, key, value, source_message_id, now_iso, now_iso),
            )
    return detected


# --------------------------------------------------------------------------
# Construcción de contexto y generación
# --------------------------------------------------------------------------

def build_context(db, user_profile_id, conversation_id, intent_name, intent_description, history_limit=8):
    parts = []

    memories = db.execute(
        "SELECT memory_type, key, value FROM memories WHERE user_profile_id = ? "
        "ORDER BY updated_at DESC LIMIT 10",
        (user_profile_id,),
    ).fetchall()
    if memories:
        mem_lines = [f"- {m['key']}: {m['value']}" for m in memories]
        parts.append("Memorias guardadas sobre este usuario:\n" + "\n".join(mem_lines))

    if intent_name:
        parts.append(
            f"Intención detectada por el clasificador local para el último mensaje: '{intent_name}' "
            f"({intent_description or 'sin descripción'})."
        )

    history = db.execute(
        "SELECT role, content FROM messages WHERE conversation_id = ? "
        "ORDER BY created_at DESC, id DESC LIMIT ?",
        (conversation_id, history_limit),
    ).fetchall()
    history = list(reversed(history))
    if history:
        hist_lines = [f"{'Usuario' if h['role']=='user' else 'LUCIA'}: {h['content']}" for h in history]
        parts.append("Historial reciente de la conversación:\n" + "\n".join(hist_lines))

    return "\n\n".join(parts)


def generate_llm_reply(context, message, model=None):
    """Devuelve el texto generado, o None si Ollama no responde correctamente."""
    model = model or OLLAMA_MODEL

    user_content = message
    if context:
        user_content = f"[Contexto de la base de datos local]\n{context}\n\n[Mensaje del usuario]\n{message}"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "stream": False,
    }

    try:
        req = urllib.request.Request(
            f"{OLLAMA_HOST}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = data.get("message", {}).get("content", "").strip()
            return text or None
    except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError, KeyError):
        return None
