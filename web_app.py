import json
import re
import secrets
import sqlite3
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime
from functools import lru_cache, wraps
from pathlib import Path
from threading import Lock, Thread
from time import perf_counter

from local_models import FORMATS, MODELS, ROOT, render
from prompt_editor import MAX_PROMPT_LENGTH, improve_prompt, update_format, without_format

from flask import (Flask, abort, flash, g, jsonify, redirect, render_template,
                   request, send_from_directory, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash


def create_app(data_dir=ROOT / "results" / "web_data"):
    data_dir = Path(data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    images = data_dir / "images"
    images.mkdir(exist_ok=True)
    secret_file = data_dir / "session.key"
    try:
        with secret_file.open("x", encoding="ascii") as file:
            file.write(secrets.token_hex(32))
    except FileExistsError:
        pass

    app = Flask(__name__)
    app.config.update(SECRET_KEY=secret_file.read_text(encoding="ascii"),
                      MAX_CONTENT_LENGTH=16_384, SESSION_COOKIE_SAMESITE="Lax")
    work_lock = Lock()

    @contextmanager
    def database():
        db = sqlite3.connect(data_dir / "history.sqlite3")
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    with database() as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, password TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS generations (
                id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
                source_id INTEGER REFERENCES generations(id), prompt TEXT NOT NULL,
                model TEXT, format TEXT NOT NULL, state TEXT NOT NULL,
                created TEXT NOT NULL, seconds REAL, message TEXT
            );
            CREATE INDEX IF NOT EXISTS generations_owner ON generations(user_id, id);
        """)
        db.execute("UPDATE generations SET state='error', message='Работа прервана при остановке сайта.' "
                   "WHERE state='running'")

    def login_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if g.user_id is None:
                return redirect(url_for("login"))
            return view(*args, **kwargs)
        return wrapped

    @app.before_request
    def prepare_request():
        g.user_id = session.get("user_id")
        if "csrf" not in session:
            session["csrf"] = secrets.token_hex(24)
        if request.method == "POST":
            token = request.headers.get("X-CSRF-Token") or request.form.get("csrf", "")
            if token != session["csrf"]:
                abort(403)

    @app.after_request
    def private_content(response):
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.context_processor
    def labels():
        return {"models": MODELS, "formats": FORMATS}

    @app.route("/register", methods=["GET", "POST"], endpoint="register")
    @app.route("/login", methods=["GET", "POST"])
    def login():
        registering = request.path == "/register"
        if request.method == "POST":
            username = request.form.get("username", "").strip().casefold()
            password = request.form.get("password", "")
            if not re.fullmatch(r"[a-zа-яё0-9_]{3,30}", username) or not 8 <= len(password) <= 128:
                flash("Логин: от 3 до 30 букв, цифр или знаков _. Пароль: от 8 до 128 символов.")
            else:
                with database() as db:
                    user = db.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
                    if registering:
                        try:
                            user_id = db.execute("INSERT INTO users(username,password) VALUES (?,?)",
                                                 (username, generate_password_hash(password))).lastrowid
                        except sqlite3.IntegrityError:
                            user_id = None
                            flash("Этот логин уже занят.")
                    elif user and check_password_hash(user["password"], password):
                        user_id = user["id"]
                    else:
                        user_id = None
                        flash("Неверный логин или пароль.")
                if user_id is not None:
                    session.clear()
                    session["user_id"] = user_id
                    session["username"] = username
                    return redirect(url_for("home"))
        return render_template("login.html", registering=registering)

    @app.post("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    def owned_result(image_id):
        with database() as db:
            row = db.execute("SELECT * FROM generations WHERE id=? AND user_id=?",
                             (image_id, g.user_id)).fetchone()
        if row is None:
            abort(404)
        return row

    def image_path(image_id):
        return images / f"{image_id}.png"

    @app.get("/")
    @login_required
    def home():
        return render_template("home.html")

    @app.get("/history")
    @login_required
    def history():
        with database() as db:
            items = db.execute("SELECT * FROM generations WHERE user_id=? ORDER BY id DESC",
                               (g.user_id,)).fetchall()
        return render_template("history.html", items=items)

    @app.get("/result/<int:image_id>")
    @login_required
    def result(image_id):
        item = owned_result(image_id)
        return render_template("result.html", item=item)

    @app.get("/image/<int:image_id>")
    @login_required
    def file(image_id):
        if owned_result(image_id)["state"] != "done":
            abort(404)
        return send_from_directory(images, f"{image_id}.png",
                                   as_attachment=request.args.get("download") == "1")

    def checked_prompt():
        prompt = request.form.get("prompt", "").strip()
        if not 3 <= len(prompt) <= MAX_PROMPT_LENGTH or not re.search(r"[а-яё]", prompt, re.IGNORECASE):
            raise ValueError("Введите описание на русском языке длиной от 3 до 350 символов.")
        return prompt

    def text_operation(command, prompt):
        run = subprocess.run(
            [sys.executable, "-X", "utf8", str(ROOT / "local_models.py")],
            input=json.dumps([command, prompt]), encoding="utf-8", errors="replace",
            capture_output=True, timeout=600,
        )
        if run.returncode:
            app.logger.error("Операция %s: %s", command, run.stderr.strip())
            raise RuntimeError("Не удалось запустить текстовую модель. Проверьте доступность файлов модели.")
        return json.loads(run.stdout.strip().splitlines()[-1])

    @lru_cache(maxsize=32)
    def recommendation(prompt):
        return text_operation("classify", without_format(prompt))

    @app.post("/prompt/<operation>")
    @login_required
    def prompt_action(operation):
        if operation not in ("correct", "classify"):
            abort(404)
        if not work_lock.acquire(blocking=False):
            return jsonify(error="Дождитесь окончания текущей обработки."), 409
        try:
            prompt = checked_prompt()
            if operation == "correct":
                image_format = request.form.get("format")
                if image_format not in FORMATS:
                    raise ValueError("Выберите формат изображения.")
                corrected = text_operation("correct", without_format(prompt))
                return jsonify(text=improve_prompt(prompt, corrected, image_format))
            name, _, category = MODELS[recommendation(prompt)]
            return jsonify(text=f"Категория «{category}». Рекомендуемая модель: {name}.")
        except ValueError as error:
            return jsonify(error=str(error)), 400
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            app.logger.error("%s", error)
            return jsonify(error="Не удалось обработать запрос. Проверьте доступность файлов модели."), 503
        finally:
            work_lock.release()

    def generate_image(image_id, prompt, key, image_format, source_id):
        temporary = images / f"{image_id}.part"
        try:
            if key == "auto":
                key = recommendation(prompt)
            with database() as db:
                db.execute("UPDATE generations SET model=?, message=? WHERE id=?",
                           (key, "Модель выбрана. Подготавливаем изображение.", image_id))
            translated = text_operation("translate", prompt)
            started = perf_counter()
            source = image_path(source_id) if source_id is not None else None
            render(key, image_format, translated, secrets.randbits(32), temporary, source)
            temporary.replace(image_path(image_id))
            with database() as db:
                db.execute("UPDATE generations SET state='done', seconds=?, message=NULL WHERE id=?",
                           (perf_counter() - started, image_id))
        except Exception as error:
            app.logger.exception("Ошибка генерации %s", image_id)
            message = str(error) if isinstance(error, (ValueError, RuntimeError)) else ""
            if not message or len(message) > 160 or not re.search(r"[а-яё]", message, re.IGNORECASE):
                message = "Не удалось создать изображение. Проверьте доступность файлов модели."
            with database() as db:
                db.execute("UPDATE generations SET state='error', message=? WHERE id=?",
                           (message, image_id))
        finally:
            try:
                temporary.unlink(missing_ok=True)
            finally:
                work_lock.release()

    def enqueue(prompt, key, image_format, source_id=None):
        if not work_lock.acquire(blocking=False):
            raise ValueError("Уже выполняется другая операция. Дождитесь её окончания.")
        try:
            with database() as db:
                image_id = db.execute(
                    "INSERT INTO generations(user_id,source_id,prompt,model,format,state,created,message) "
                    "VALUES (?,?,?,?,?,'running',?,?)",
                    (g.user_id, source_id, prompt, None if key == "auto" else key, image_format,
                     datetime.now().strftime("%d.%m.%Y %H:%M"),
                     "Анализируем запрос." if key == "auto" else "Подготавливаем модель."),
                ).lastrowid
            Thread(target=generate_image, args=(image_id, prompt, key, image_format, source_id),
                   daemon=True).start()
        except Exception:
            work_lock.release()
            raise
        return redirect(url_for("result", image_id=image_id))

    @app.post("/generate")
    @login_required
    def start_generation():
        try:
            prompt = checked_prompt()
            key = request.form.get("model", "auto")
            image_format = request.form.get("format")
            if (key != "auto" and key not in MODELS) or image_format not in FORMATS:
                raise ValueError("Выберите модель и формат изображения.")
            return enqueue(update_format(prompt, image_format), key, image_format)
        except ValueError as error:
            flash(str(error))
            return render_template("home.html", prompt=request.form.get("prompt", "")), 400

    @app.post("/result/<int:image_id>/edit")
    @login_required
    def edit(image_id):
        item = owned_result(image_id)
        if item["state"] != "done":
            abort(409)
        try:
            return enqueue(checked_prompt(), item["model"], item["format"], image_id)
        except ValueError as error:
            flash(str(error))
            return redirect(url_for("result", image_id=image_id))

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, use_reloader=False)
