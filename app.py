"""
LUCIA - Agente conversacional local (español / inglés)
Backend Flask. Corre 100% en local, sin llamadas a APIs externas.

Motor de respuesta (híbrido):
1. Normaliza el mensaje del usuario.
2. Compara contra intent_examples y phrase_patterns (similitud de tokens,
   ponderada por frequency_score del vocabulario) para detectar la intención
   -- esto SIEMPRE corre, sirve tanto para elegir plantilla como para dar
   contexto al modelo de texto libre.
3a. Si hay un modelo local corriendo en Ollama, genera la respuesta como
    TEXTO LIBRE (llm_engine.generate_llm_reply), usando como contexto:
    intención detectada, memorias del usuario guardadas en la base, e
    historial reciente de la conversación.
3b. Si Ollama no está disponible, cae automáticamente al modo PLANTILLA:
    elige una respuesta de response_templates (weighted random por
    success_score).
4. Guarda el mensaje, la intención detectada y la confianza en la base.
   Si el mensaje del usuario revela un dato personal ("me llamo...",
   "vivo en...", "prefiero..."), se guarda en la tabla memories.
5. Cuando el usuario da feedback (👍/👎): si la respuesta vino de una
   plantilla, ajusta su success_score (igual que agent_learning.py); si
   vino del LLM, ajusta base_confidence de la intención detectada.
"""

import os
import random
import re
import sqlite3
import unicodedata
from datetime import datetime, timezone

from flask import Flask, g, jsonify, request, send_from_directory

import llm_engine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "lucia.db")

app = Flask(__name__, static_folder="static", template_folder="templates")

# --------------------------------------------------------------------------
# DB helpers
# --------------------------------------------------------------------------

def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


@app.teardown_appcontext
def close_db(exception=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def now_iso():
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------
# Normalización y matching de texto
# --------------------------------------------------------------------------

try:
    import jieba

    jieba.setLogLevel(60)  # silencia el log de construcción del diccionario
    _JIEBA_AVAILABLE = True
except ImportError:
    _JIEBA_AVAILABLE = False

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def strip_accents(text):
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def normalize(text):
    text = text.lower().strip()
    text = strip_accents(text)
    # OJO: antes este regex descartaba cualquier carácter no latino (incluido
    # el chino). Ahora conservamos letras/números de CUALQUIER idioma
    # (\w con Unicode) y colapsamos separadores.
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text):
    normalized = normalize(text)
    if _CJK_RE.search(normalized):
        if _JIEBA_AVAILABLE:
            # jieba segmenta cadenas de caracteres chinos en palabras reales
            # (ej. "我们" en vez de "我" + "们" sueltos).
            return [t for t in jieba.lcut(normalized) if t.strip()]
        # sin jieba instalado: separamos carácter por carácter como respaldo
        return [c for c in normalized if not c.isspace()]
    return [t for t in normalized.split(" ") if t]


_VOCAB_CACHE = None


def get_vocab_scores(db):
    """term_normalizado -> frequency_score (máximo entre idiomas)."""
    global _VOCAB_CACHE
    if _VOCAB_CACHE is None:
        rows = db.execute(
            "SELECT normalized, MAX(frequency_score) AS score FROM vocabulary_entries GROUP BY normalized"
        ).fetchall()
        _VOCAB_CACHE = {r["normalized"]: r["score"] for r in rows}
    return _VOCAB_CACHE


def token_weight(token, vocab_scores):
    # Palabras frecuentes (artículos, pronombres) pesan menos que palabras
    # específicas de la frase, para que el matching se fije en lo distintivo.
    score = vocab_scores.get(token)
    if score is None:
        return 1.0  # término desconocido -> probablemente muy distintivo
    return max(0.05, 1.0 - score)


def similarity(msg_tokens, example_tokens, vocab_scores):
    if not msg_tokens or not example_tokens:
        return 0.0
    set_a, set_b = set(msg_tokens), set(example_tokens)
    shared = set_a & set_b
    if not shared:
        return 0.0
    weight_shared = sum(token_weight(t, vocab_scores) for t in shared)
    weight_union = sum(token_weight(t, vocab_scores) for t in (set_a | set_b))
    return weight_shared / weight_union if weight_union else 0.0


def detect_intent(db, message):
    vocab_scores = get_vocab_scores(db)
    msg_tokens = tokenize(message)

    best_intent_id = None
    best_score = 0.0

    examples = db.execute(
        "SELECT intent_id, normalized FROM intent_examples"
    ).fetchall()
    for row in examples:
        ex_tokens = tokenize(row["normalized"])
        score = similarity(msg_tokens, ex_tokens, vocab_scores)
        if score > best_score:
            best_score = score
            best_intent_id = row["intent_id"]

    # también probamos contra phrase_patterns, por si aportan más señal
    patterns = db.execute(
        "SELECT normalized, usage_context FROM phrase_patterns"
    ).fetchall()
    for row in patterns:
        p_tokens = tokenize(row["normalized"])
        score = similarity(msg_tokens, p_tokens, vocab_scores) * 0.6  # menor peso, no tienen intent asociado directo
        # no cambia intención, pero podría reforzar confianza global; lo omitimos por simplicidad

    return best_intent_id, round(best_score, 4)


FALLBACK_RESPONSES = [
    "No estoy seguro de haber entendido bien. ¿Puedes darme un poco más de detalle?",
    "Aún no tengo una intención clara para eso. ¿Me lo explicas de otra forma?",
    "Todavía estoy aprendiendo esa parte. ¿Puedes reformularlo?",
]

CONFIDENCE_THRESHOLD = 0.18


def pick_template(db, intent_id):
    templates = db.execute(
        "SELECT id, template, success_score FROM response_templates WHERE intent_id = ?",
        (intent_id,),
    ).fetchall()
    if not templates:
        return None
    weights = [max(0.05, t["success_score"]) for t in templates]
    chosen = random.choices(templates, weights=weights, k=1)[0]
    return chosen


def generate_reply(db, message, user_profile_id, conversation_id):
    intent_id, confidence = detect_intent(db, message)
    intent_row = None
    if intent_id is not None:
        intent_row = db.execute(
            "SELECT name, description FROM intents WHERE id = ?", (intent_id,)
        ).fetchone()
    intent_name = intent_row["name"] if intent_row else None

    # --- 1) intentamos texto libre con un modelo local (Ollama) ---
    if llm_engine.check_ollama():
        context = llm_engine.build_context(
            db,
            user_profile_id,
            conversation_id,
            intent_name,
            intent_row["description"] if intent_row else None,
        )
        llm_text = llm_engine.generate_llm_reply(context, message)
        if llm_text:
            return {
                "text": llm_text,
                "intent_id": intent_id,
                "intent_name": intent_name,
                "confidence": confidence,
                "template_id": None,
                "source": "llm",
            }
        # si el LLM falló a mitad de camino, seguimos al modo plantilla abajo

    # --- 2) modo plantilla (respaldo, o modo único si no hay Ollama) ---
    if intent_id is None or confidence < CONFIDENCE_THRESHOLD:
        return {
            "text": random.choice(FALLBACK_RESPONSES),
            "intent_id": None,
            "intent_name": None,
            "confidence": confidence,
            "template_id": None,
            "source": "template",
        }

    template_row = pick_template(db, intent_id)

    if template_row is None:
        return {
            "text": random.choice(FALLBACK_RESPONSES),
            "intent_id": intent_id,
            "intent_name": intent_name,
            "confidence": confidence,
            "template_id": None,
            "source": "template",
        }

    db.execute(
        "UPDATE response_templates SET usage_count = usage_count + 1 WHERE id = ?",
        (template_row["id"],),
    )

    return {
        "text": template_row["template"],
        "intent_id": intent_id,
        "intent_name": intent_name,
        "confidence": confidence,
        "template_id": template_row["id"],
        "source": "template",
    }


# --------------------------------------------------------------------------
# Conversaciones / mensajes
# --------------------------------------------------------------------------

def ensure_default_profile(db):
    row = db.execute(
        "SELECT id FROM user_profiles WHERE external_user_id = 'local_user'"
    ).fetchone()
    if row:
        return row["id"]
    cur = db.execute(
        "INSERT INTO user_profiles (external_user_id, display_name, language, preferred_tone, created_at, updated_at) "
        "VALUES ('local_user', 'Usuario', 'es', 'claro', ?, ?)",
        (now_iso(), now_iso()),
    )
    db.commit()
    return cur.lastrowid


@app.route("/")
def index():
    return send_from_directory(app.template_folder, "index.html")


@app.route("/api/conversations", methods=["GET"])
def list_conversations():
    db = get_db()
    rows = db.execute(
        "SELECT id, title, started_at, updated_at FROM conversations ORDER BY updated_at DESC"
    ).fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/api/conversations", methods=["POST"])
def create_conversation():
    db = get_db()
    profile_id = ensure_default_profile(db)
    ts = now_iso()
    cur = db.execute(
        "INSERT INTO conversations (user_profile_id, title, started_at, updated_at, summary) "
        "VALUES (?, ?, ?, ?, ?)",
        (profile_id, "Nueva conversación", ts, ts, None),
    )
    db.commit()
    return jsonify({"id": cur.lastrowid, "title": "Nueva conversación", "started_at": ts, "updated_at": ts})


@app.route("/api/conversations/<int:conv_id>", methods=["DELETE"])
def delete_conversation(conv_id):
    db = get_db()
    db.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
    db.commit()
    return jsonify({"ok": True})


@app.route("/api/conversations/<int:conv_id>/messages", methods=["GET"])
def get_messages(conv_id):
    db = get_db()
    rows = db.execute(
        "SELECT m.id, m.role, m.content, m.intent_id, m.confidence, m.response_source, m.created_at, i.name AS intent_name "
        "FROM messages m LEFT JOIN intents i ON m.intent_id = i.id "
        "WHERE m.conversation_id = ? ORDER BY m.created_at ASC, m.id ASC",
        (conv_id,),
    ).fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    conv_id = data.get("conversation_id")
    message = (data.get("message") or "").strip()

    if not message:
        return jsonify({"error": "mensaje vacío"}), 400

    db = get_db()
    profile_id = ensure_default_profile(db)

    if not conv_id:
        ts = now_iso()
        title = message[:40] + ("…" if len(message) > 40 else "")
        cur = db.execute(
            "INSERT INTO conversations (user_profile_id, title, started_at, updated_at, summary) "
            "VALUES (?, ?, ?, ?, ?)",
            (profile_id, title, ts, ts, None),
        )
        conv_id = cur.lastrowid
    else:
        conv = db.execute("SELECT id, title FROM conversations WHERE id = ?", (conv_id,)).fetchone()
        if conv is None:
            return jsonify({"error": "conversación no encontrada"}), 404
        if conv["title"] == "Nueva conversación":
            new_title = message[:40] + ("…" if len(message) > 40 else "")
            db.execute("UPDATE conversations SET title = ? WHERE id = ?", (new_title, conv_id))

    ts_user = now_iso()
    cur = db.execute(
        "INSERT INTO messages (conversation_id, role, content, normalized, intent_id, confidence, created_at) "
        "VALUES (?, 'user', ?, ?, NULL, NULL, ?)",
        (conv_id, message, normalize(message), ts_user),
    )
    user_message_id = cur.lastrowid

    # extrae y guarda datos personales que el usuario haya revelado ("me llamo...", etc.)
    detected_memories = llm_engine.save_memories(db, profile_id, message, user_message_id, ts_user)

    reply = generate_reply(db, message, profile_id, conv_id)

    ts_bot = now_iso()
    cur = db.execute(
        "INSERT INTO messages (conversation_id, role, content, normalized, intent_id, confidence, created_at, response_source) "
        "VALUES (?, 'assistant', ?, ?, ?, ?, ?, ?)",
        (conv_id, reply["text"], normalize(reply["text"]), reply["intent_id"], reply["confidence"], ts_bot, reply["source"]),
    )
    assistant_message_id = cur.lastrowid

    db.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (ts_bot, conv_id))
    db.commit()

    return jsonify(
        {
            "conversation_id": conv_id,
            "message_id": assistant_message_id,
            "reply": reply["text"],
            "intent_name": reply["intent_name"],
            "confidence": reply["confidence"],
            "template_id": reply["template_id"],
            "source": reply["source"],
            "memories_saved": [{"type": t, "value": v} for t, _, v in detected_memories],
        }
    )


@app.route("/api/feedback", methods=["POST"])
def feedback():
    """rating: 1 (👍) o -1 (👎).
    Si la respuesta vino de una plantilla, ajusta su success_score.
    Si vino del LLM (texto libre), ajusta base_confidence de la intención
    detectada -- no se puede "reentrenar" el modelo local, pero sí afinar
    qué tanto confiamos en esa clasificación de intención a futuro.
    """
    data = request.get_json(force=True)
    message_id = data.get("message_id")
    rating = data.get("rating")

    if rating not in (-1, 0, 1):
        return jsonify({"error": "rating debe ser -1, 0 o 1"}), 400

    db = get_db()
    msg = db.execute(
        "SELECT id, intent_id FROM messages WHERE id = ?", (message_id,)
    ).fetchone()
    if msg is None:
        return jsonify({"error": "mensaje no encontrado"}), 404

    ts = now_iso()
    db.execute(
        "INSERT INTO feedback (message_id, intent_id, rating, correction, notes, created_at) "
        "VALUES (?, ?, ?, NULL, NULL, ?)",
        (message_id, msg["intent_id"], rating, ts),
    )

    if msg["intent_id"] is not None:
        # localizamos la plantilla más probable (misma intención, más usada recientemente)
        template = db.execute(
            "SELECT id, success_score FROM response_templates WHERE intent_id = ? "
            "ORDER BY usage_count DESC LIMIT 1",
            (msg["intent_id"],),
        ).fetchone()

        if template is not None and template["success_score"] is not None:
            old_score = float(template["success_score"])
            new_score = max(0.0, min(1.0, old_score + 0.06 * rating))
            db.execute(
                "UPDATE response_templates SET success_score = ? WHERE id = ?",
                (new_score, template["id"]),
            )
            db.execute(
                "INSERT INTO learning_events (event_type, target_table, target_id, old_value, new_value, reason, created_at) "
                "VALUES ('score_update', 'response_templates', ?, ?, ?, 'user_feedback', ?)",
                (template["id"], old_score, new_score, ts),
            )

        intent_row = db.execute(
            "SELECT base_confidence FROM intents WHERE id = ?", (msg["intent_id"],)
        ).fetchone()
        if intent_row is not None:
            old_conf = float(intent_row["base_confidence"])
            new_conf = max(0.0, min(1.0, old_conf + 0.03 * rating))
            db.execute(
                "UPDATE intents SET base_confidence = ? WHERE id = ?",
                (new_conf, msg["intent_id"]),
            )
            db.execute(
                "INSERT INTO learning_events (event_type, target_table, target_id, old_value, new_value, reason, created_at) "
                "VALUES ('score_update', 'intents', ?, ?, ?, 'user_feedback', ?)",
                (msg["intent_id"], old_conf, new_conf, ts),
            )

    db.commit()
    return jsonify({"ok": True})


@app.route("/api/engine-status", methods=["GET"])
def engine_status():
    available = llm_engine.check_ollama()
    return jsonify(
        {
            "llm_available": available,
            "model": llm_engine.OLLAMA_MODEL if available else None,
            "models_found": llm_engine.list_local_models() if available else [],
        }
    )


@app.route("/api/stats", methods=["GET"])
def stats():
    db = get_db()
    vocab = db.execute(
        "SELECT language, COUNT(*) AS n FROM vocabulary_entries GROUP BY language"
    ).fetchall()
    intents_n = db.execute("SELECT COUNT(*) AS n FROM intents").fetchone()["n"]
    templates_n = db.execute("SELECT COUNT(*) AS n FROM response_templates").fetchone()["n"]
    messages_n = db.execute("SELECT COUNT(*) AS n FROM messages").fetchone()["n"]
    feedback_n = db.execute("SELECT COUNT(*) AS n FROM feedback").fetchone()["n"]
    return jsonify(
        {
            "vocabulary": {r["language"]: r["n"] for r in vocab},
            "intents": intents_n,
            "templates": templates_n,
            "messages": messages_n,
            "feedback": feedback_n,
        }
    )


if __name__ == "__main__":
    print("LUCIA corriendo en http://127.0.0.1:5000  (Ctrl+C para detener)")
    app.run(host="127.0.0.1", port=5000, debug=False)
