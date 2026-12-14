"""Private Telegram cabinet and Stars checkout."""
import asyncio
import hashlib
import json
import logging
import re
from datetime import datetime, timezone

from telegram import InlineKeyboardButton as Button, InlineKeyboardMarkup, LabeledPrice, Update
from telegram.error import BadRequest
from telegram.ext import Application, TypeHandler

from .accounts import Problem
from .engine import MAX_SOURCE, unpack
from .service import NOT_ENTRY, EntryChoice, Service


ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
GITHUB = re.compile(r"https://github\.com/\S+")
LOG_TEXT = 3500


def keyboard(*rows) -> InlineKeyboardMarkup:
    """Convert rows of (title, action) pairs into callback buttons."""
    return InlineKeyboardMarkup([[Button(title, callback_data=data) for title, data in row] for row in rows])


def app_name(stem: str) -> str:
    """Turn a file name such as Deadcheck_Bot into an app name such as deadcheck-bot."""
    name = re.sub(r"[^a-z0-9-]+", "-", stem.lower()).strip("-")[:32].strip("-")
    return name if name[:1].isalpha() else ("app-" + name)[:32].strip("-")


def project(files: dict[str, str]) -> tuple[str, str | None]:
    """Guess runtime and entry of an uploaded archive: main.py, one .py at the root, or npm."""
    if "main.py" in files:
        return "python", "main.py"
    scripts = [name for name in files if name.endswith(".py") and "/" not in name and not NOT_ENTRY.fullmatch(name)]
    if "package.json" in files and not scripts:
        return "npm", None
    if len(scripts) == 1:
        return "python", scripts[0]
    raise Problem("Add main.py, a single .py file at the root, or package.json to the archive")


def shown(var: dict) -> str:
    """Render one variable from Service.env_view."""
    if var["auto"]:
        return "auto (PostgreSQL)"
    return var["value"] if var["set"] else "<not set>"


class Cabinet:
    """Only the private chat's Telegram user ID determines identity."""

    def __init__(self, service: Service, support: str, terms: str = ""):
        self.service, self.support = service, support
        self.accounts = service.accounts
        if terms and not terms.startswith("https://"):
            raise ValueError("TERMS_URL must use HTTPS")
        self.terms = terms
        self.version = hashlib.sha256(terms.encode()).hexdigest()[:16]
        # Telegram user ID -> (app ID, variable or None for NAME=value input).
        self.pending: dict[int, tuple[str, str | None]] = {}
        # Telegram user ID -> ("source" | "pip", app ID) waiting for a file, link, code or packages.
        self.awaiting: dict[int, tuple[str, str]] = {}
        # Telegram user ID -> (app ID, source kwargs, candidate entry files) after an ambiguous source.
        self.choosing: dict[int, tuple[str, dict, list[str]]] = {}

    def dashboard_url(self) -> str:
        """Public console address: DASHBOARD_URL, else the API hostname."""
        base = self.service.dashboard_url or (f"https://{self.service.api_host}/" if self.service.api_host else "")
        return base if base.endswith("/") or not base else base + "/"

    async def handle(self, update: Update, context) -> None:
        """Handle authenticated Telegram updates, including checkout without a chat."""
        if not update.effective_user:
            return
        uid = update.effective_user.id
        query = update.pre_checkout_query
        now = int(self.service.clock())
        if query:
            try:
                if not self.terms or not self.accounts.allowed(uid):
                    raise Problem("Checkout unavailable")
                self.accounts.payment(uid, query.invoice_payload, query.currency, query.total_amount, now)
            except Problem as exc:
                await query.answer(ok=False, error_message=str(exc))
            else:
                await query.answer(ok=True)
            return
        if not update.effective_chat or update.effective_chat.id != uid or update.effective_chat.type != "private":
            return
        msg = update.effective_message
        if not msg or update.edited_message:
            return
        if msg.successful_payment:
            pay = msg.successful_payment
            try:
                self.accounts.payment(uid, pay.invoice_payload, pay.currency, pay.total_amount, now,
                                      pay.telegram_payment_charge_id)
            except Problem:
                logging.error("Uncredited payment for user %s, invoice %s", uid, pay.invoice_payload)
                await msg.reply_text("Payment needs manual review. Keep your receipt and use /paysupport.")
                return
            await msg.reply_text("Pass activated. Restart any apps stopped by the plan change.")
            await self._home(uid, msg.reply_text)
            return
        if not self.accounts.allowed(uid):
            await msg.reply_text("Private pilot. Contact " + self.support)
            return
        self.accounts.register(uid)
        cb = update.callback_query
        if cb:
            await cb.answer()
        try:
            if msg.document and not cb:
                await self._upload(uid, msg, context)
                return
            if not cb and msg.text and not msg.text.startswith("/") and uid in self.pending:
                await self._env_input(uid, msg.text, msg.reply_text)
                return
            if not cb and msg.text and not msg.text.startswith("/") and uid in self.awaiting:
                await self._awaited_text(uid, msg.text, msg.reply_text)
                return
            self.pending.pop(uid, None)
            self.awaiting.pop(uid, None)
            choosing = self.choosing.pop(uid, None)
            parts = (cb.data if cb else msg.text or "/help").split()
            command, *args = parts or ["/help"]
            command = command.split("@")[0].lstrip("/")
            reply = msg.reply_text
            render = cb.edit_message_text if cb else reply
            if command == "start" and args == ["plans"]:
                command = "plans"
            if command in ("start", "menu", "list"):
                await self._home(uid, render)
            elif command == "cancel":
                await reply("Cancelled.")
            elif command == "env" and len(args) == 1:
                await self._env_menu(uid, args[0], render)
            elif command == "envset" and len(args) == 2 and args[1].isdigit():
                app = self.service.view(self.accounts.app(uid, args[0]))
                names = [v["name"] for v in await self.service.env_view(uid, args[0])]
                if int(args[1]) >= len(names):
                    raise Problem("The variable list changed. Open Env again.")
                name = names[int(args[1])]
                self.pending[uid] = (args[0], name)
                await reply(f"Send a value for {name} in {app['name']}.\n"
                            "Send - to remove it, /cancel to keep it."
                            + ("\nThe app restarts to apply it." if app["started"] else ""))
            elif command == "envadd" and len(args) == 1:
                app = self.service.view(self.accounts.app(uid, args[0]))
                self.pending[uid] = (args[0], None)
                await reply(f"Send NAME=value for {app['name']}, one per line. "
                            "NAME=- removes a variable. /cancel to stop.")
            elif command == "source" and len(args) == 1:
                app = self.service.view(self.accounts.app(uid, args[0]))
                if app["kind"] == "docker":
                    raise Problem("Docker apps have no source.")
                self.awaiting[uid] = ("source", args[0])
                await reply(f"🔀 New source for {app['name']}. Send one of:\n"
                            "• a .py file — replaces the entry file, other files and requirements.txt stay\n"
                            "• Python code as a message — same as a .py file\n"
                            "• a .zip project — replaces all files\n"
                            "• a GitHub link, optionally followed by the entry file, "
                            "e.g. https://github.com/owner/repo/tree/main/bots bot.py\n"
                            "Environment, database and /app data are kept, the old version stays in Versions"
                            + (", and the app restarts." if app["started"] else ".") + " /cancel to stop.")
            elif command == "entry" and len(args) == 2 and args[1].isdigit():
                if not choosing or choosing[0] != args[0] or int(args[1]) >= len(choosing[2]):
                    raise Problem("This choice expired. Press 🔀 Source and send the source again.")
                key, source, choices = choosing
                await self._replace(uid, key, reply, **source, entry=choices[int(args[1])])
            elif command == "pip" and len(args) == 1:
                app = self.service.view(self.accounts.app(uid, args[0]))
                if app["kind"] != "python":
                    raise Problem("Pip packages apply to Python apps.")
                self.awaiting[uid] = ("pip", args[0])
                await reply(f"📦 Send packages for {app['name']}, e.g. python-telegram-bot==21.6 yt-dlp[default]. "
                            "They are saved to requirements.txt and installed when the app starts"
                            + (" (it restarts now)." if app["started"] else ".") + " /cancel to stop.")
            elif command in ("logs", "logsr", "logsd") and len(args) == 1:
                await self._logs(uid, args[0], command, reply, cb, context)
            elif command == "paysupport":
                await reply("Payment help and refunds: " + self.support)
            elif command == "terms":
                await reply(self.terms or "Sales are disabled.")
            elif command == "web":
                base = self.dashboard_url()
                if not base:
                    raise Problem("The dashboard has no public address. Set DASHBOARD_URL or API_HOST.")
                ticket = self.accounts.ticket(uid, now)
                await reply("Web dashboard. The button signs you in once within two minutes. Do not forward it.",
                            reply_markup=InlineKeyboardMarkup([[Button("Open dashboard",
                                                                       url=f"{base}#login={ticket}")]]),
                            protect_content=True)
            elif command == "token":
                await reply("Save this API token privately. The previous token is invalid.\n"
                            + self.accounts.rotate(uid), protect_content=True)
            elif command == "revoke":
                self.accounts.rotate(uid, True)
                await reply("API access revoked.")
            elif command == "plans":
                plans = self.accounts.plans
                text = ["30-day passes • manual renewal", "Free • 1 app • 3 hours/day • ¼ CPU • 256 MiB"]
                rows = []
                for tier in ("pro", "scale"):
                    p = plans[tier]
                    text.append(f"{tier.title()} • {p.slots} apps • {p.cpu} CPU • {p.memory_mib} MiB each")
                    if self.terms:
                        rows.append([(f"Buy {tier.title()} · {p.stars} Stars", "buy " + tier)])
                if not self.terms:
                    text.append("Sales are disabled.")
                text.append("Paid plans have no daily timer. Tier changes stop running apps. "
                            "Capacity is shared. /paysupport for help.")
                await render("\n".join(text), reply_markup=keyboard(*rows, [("Back", "menu")]))
            elif command == "buy" and len(args) == 1:
                if not self.terms or args[0] not in ("pro", "scale"):
                    raise Problem("Plan unavailable")
                await render(f"Read the terms before purchasing {args[0].title()}: {self.terms}",
                             reply_markup=keyboard([("I have read and agree", f"agree {args[0]} {self.version}")],
                                                   [("Cancel", "menu")]))
            elif command == "agree" and cb and self.terms and len(args) == 2 and args[1] == self.version:
                tier = args[0]
                payload = self.accounts.invoice(uid, tier, now)
                await context.bot.send_invoice(
                    chat_id=uid, title=f"PyManager {tier.title()}",
                    description="30 days of container hosting. No automatic renewal.",
                    payload=payload, provider_token="", currency="XTR", start_parameter="plans",
                    prices=[LabeledPrice(tier, self.accounts.plans[tier].stars)])
            elif command == "docker" and len(args) in (2, 3):
                await self._create(uid, reply, dict(name=args[0], kind="docker", image=args[1]), args[2:])
            elif command == "git" and 2 <= len(args) <= 4:
                spec = dict(name=args[0], kind="python", git={"url": args[1]})
                rest = args[2:]
                if rest and rest[0].endswith(".py"):
                    spec["entry"] = rest.pop(0)
                elif rest and rest[0] == "npm":
                    rest.pop(0)
                    spec["kind"] = "npm"
                await reply("Downloading the repository…")
                await self._create(uid, reply, spec, rest)
            elif command == "rollback" and len(args) == 2:
                await self._detail(await self.service.rollback(uid, args[0], args[1]), render)
            elif command in ("sync", "versions", "pg") and len(args) == 1:
                key = args[0]
                if command == "sync":
                    await self._detail(await self.service.sync(uid, key), render)
                elif command == "pg":
                    current = self.service.view(self.accounts.app(uid, key))["postgres"]
                    await self._detail(await self.service.configure(uid, key, {"postgres": not current}), render)
                else:
                    rows = [[(("● " if r["current"] else "") + datetime.fromtimestamp(r["created"], timezone.utc)
                              .strftime("%m-%d %H:%M ") + (r["note"] or ""), f"rollback {key} {r['revision']}")]
                            for r in self.service.revisions(uid, key)]
                    await render("Versions, newest first. Choose one to switch to it. Files in /app are kept.",
                                 reply_markup=keyboard(*rows, [("Back", "show " + key)]))
            elif command in ("show", "startapp", "stop", "restart", "stats", "remove", "delete") and len(args) == 1:
                key = args[0]
                app = self.service.view(self.accounts.app(uid, key))
                if command == "remove":
                    await render(f"Delete {app['name']} permanently with its source, versions, /app data"
                                 + (" and its PostgreSQL database" if app["postgres"] else "") + "?",
                                 reply_markup=keyboard([("Delete", "delete " + key), ("Cancel", "show " + key)]))
                elif command == "stats":
                    await reply(str(await self.service.action(uid, key, command))[-LOG_TEXT:])
                else:
                    if command != "show":
                        app = await self.service.action(uid, key, "start" if command == "startapp" else command)
                    if command == "delete":
                        await self._home(uid, render)
                    else:
                        await self._detail(app, render)
            else:
                await render("Send a .py file or UTF-8 .zip with main.py or package.json. "
                             "Caption: app-name [port]. Max 512 KiB.\n"
                             "A file named like an existing app (or with its name as caption) updates it; "
                             "🔀 Source in an app also takes code or a GitHub link.\n"
                             "/git name https://github.com/owner/repo [entry.py | npm] [port]\n"
                             "Add /tree/branch/folder to the URL for a branch or subfolder.\n"
                             "/docker name image-alias [port]\nImages: "
                             + (", ".join(sorted(self.service.engine.images)) or "none") +
                             "\nEnvironment variables: open an app and press Env."
                             "\nWeb dashboard: /web. API key for scripts: /token, /revoke disables it."
                             "\n/menu • /plans • /paysupport", reply_markup=keyboard([("Back", "menu")]))
        except Problem as exc:
            await msg.reply_text(str(exc))

    async def _home(self, uid, reply):
        data = self.service.cabinet(uid)
        p = data["account"]
        remaining = p["remaining_seconds"]
        timer = "No daily timer" if remaining is None else f"{remaining // 60} free minutes left • resets 00:00 UTC"
        text = (f"My apps • {p['tier'].title()} • {len(data['apps'])}/{p['slots']}\n"
                f"{timer}\n{p['cpu']} CPU • {p['memory_mib']} MiB per app\n"
                f"Outbound internet: {'enabled' if data['egress'] else 'disabled'}")
        if p["tier"] in ("pro", "scale"):
            text += "\nExpires " + datetime.fromtimestamp(p["expires"], timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        rows = [[(f"{a['name']} · {a['state']}", "show " + a["id"])] for a in data["apps"]]
        await reply(text, reply_markup=keyboard(*rows, [("Add app / API", "help"), ("Plans", "plans")], [("Web dashboard", "web")]))

    async def _detail(self, app, reply, note: str = ""):
        key = app["id"]
        text = (note + "\n\n" if note else "") + f"{app['name']} • {app['kind']} • {app['state']}\n{key}"
        if app["url"]:
            text += "\n" + app["url"]
        git = app["git"]
        if git:
            text += (f"\nGit: {git['url']}" + (f" @ {git['branch']}" if git["branch"] else "")
                     + (f" /{git['path']}" if git["path"] else ""))
        text += "\nPostgreSQL: " + ("on" if app["postgres"] else "off")
        extra = [("⏪ Versions", "versions " + key), ("🗄 DB off" if app["postgres"] else "🗄 DB on", "pg " + key)]
        source = [] if app["kind"] == "docker" else [("🔀 Source", "source " + key)]
        if app["kind"] == "python":
            source.append(("📦 Pip", "pip " + key))
        if git:
            extra.insert(0, ("🔄 Sync", "sync " + key))
        if app["env_keys"]:
            text += "\nEnv: " + ", ".join(app["env_keys"])
        await reply(text, reply_markup=keyboard(
            [("▶ Start", "startapp " + key), ("■ Stop", "stop " + key), ("↻ Restart", "restart " + key)],
            [("📜 Logs", "logs " + key), ("🧪 Env", "env " + key), ("📊 Stats", "stats " + key)], source, extra,
            [("My apps", "menu"), ("Delete", "remove " + key)]))

    async def _env_menu(self, uid, key, reply, note: str = ""):
        app = self.service.view(self.accounts.app(uid, key))
        env = await self.service.env_view(uid, key)
        lines = [f"{v['name']} = {shown(v)}" for v in env]
        text = (note + "\n\n" if note else "") + f"🧪 Env • {app['name']}\n" + (
            "\n".join(lines) if lines else "No variables set or detected in the source.")
        text += "\nChanges restart a running app."
        buttons = [("🔧 " + v["name"], f"envset {key} {i}") for i, v in enumerate(env)]
        rows = [buttons[i:i + 2] for i in range(0, len(buttons), 2)]
        await reply(text[-4000:], reply_markup=keyboard(*rows, [("➕ Add", "envadd " + key), ("⬅ Back", "show " + key)]))

    async def _env_input(self, uid, text, reply):
        key, name = self.pending.pop(uid)
        if name:
            updates = {name: None if text.strip() == "-" else text.strip()}
        else:
            updates = {}
            for line in text.strip().splitlines():
                var, sep, value = line.partition("=")
                var = var.strip()
                if not sep or not ENV_NAME.fullmatch(var):
                    self.pending[uid] = (key, None)
                    raise Problem(f"Expected NAME=value, got: {line[:40]}. Try again or /cancel.")
                updates[var] = None if value.strip() == "-" else value.strip()
        if not updates:
            raise Problem("Nothing to change.")
        await reply("Saving…")
        _, restarted = await self.service.update_env(uid, key, updates)
        await self._env_menu(uid, key, reply, "✅ Saved" + (", app restarted." if restarted else "."))

    async def _logs(self, uid, key, command, reply, cb, context):
        app = self.service.view(self.accounts.app(uid, key))
        if command == "logsd":
            data = (await self.service.logs(uid, key, 5000)).encode()
            await context.bot.send_document(chat_id=uid, document=data or b"No output",
                                            filename=f"{app['name']}.log", protect_content=True)
            return
        tail = await self.service.logs(uid, key)
        stamp = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
        text = f"📜 {app['name']} • {app['state']} • {stamp}\n\n" + ((tail or "No output")[-LOG_TEXT:])
        markup = keyboard([("🔄 Refresh", "logsr " + key), ("⬇️ Download", "logsd " + key)],
                          [("⬅ Back", "show " + key)])
        if command == "logsr" and cb:
            try:
                await cb.edit_message_text(text, reply_markup=markup)
            except BadRequest as exc:
                if "not modified" not in str(exc).lower():
                    raise
        else:
            await reply(text, reply_markup=markup)

    async def _create(self, uid, reply, spec, ports):
        if ports:
            if len(ports) != 1 or not ports[0].isascii() or not ports[0].isdigit() or len(ports[0]) > 5:
                raise Problem("Invalid port")
            spec["port"] = int(ports[0])
        await self._detail(await self.service.create(uid, spec), reply)

    async def _upload(self, uid, msg, context):
        """A file for an app chosen with Source, or named like an existing app, updates it."""
        doc = msg.document
        target = self.awaiting.pop(uid, (None, None))
        if not doc.file_size or doc.file_size > MAX_SOURCE or not doc.file_name:
            raise Problem("Expected a project up to 512 KiB")
        lower = doc.file_name.lower()
        if not lower.endswith((".py", ".zip")):
            if target[0] == "source":
                self.awaiting[uid] = target
            raise Problem("Use a .py or .zip file")
        name, *ports = (msg.caption or "").split() or [app_name(doc.file_name.rsplit(".", 1)[0])]
        key = target[1] if target[0] == "source" else next(
            (a["id"] for a in self.accounts.apps(uid) if a["name"] == name), None)
        file = await context.bot.get_file(doc.file_id)
        raw = bytes(await file.download_as_bytearray())
        if lower.endswith(".zip"):
            files = await asyncio.to_thread(unpack, raw)
            try:
                kind, entry = project(files)
            except Problem:
                if key is None:
                    raise
                kind, entry = "python", None  # the update asks which file starts the app
        else:
            try:
                code = raw.decode()
            except UnicodeError as exc:
                raise Problem("Use UTF-8 source") from exc
            kind, entry, files = "python", "main.py", {"main.py": code}
        if key is None:
            spec = dict(name=name, kind=kind, files=files)
            if entry and entry != "main.py":
                spec["entry"] = entry
            await self._create(uid, msg.reply_text, spec, ports)
            return
        await self._replace(uid, key, msg.reply_text, files=files, kind=kind, entry=entry,
                            script=lower.endswith(".py"))

    async def _replace(self, uid, key, reply, *, files=None, git=None, kind=None, entry=None, script=False):
        app = self.service.view(self.accounts.app(uid, key))
        if script and app["kind"] == "python":
            # One script edits the entry file of the current version, like 1.x Edit.
            spec = json.loads(self.accounts.app(uid, key)["spec"])
            files = {spec.get("entry", "main.py"): files["main.py"]}
            kind, entry, overlay = "python", None, True
        else:
            overlay = False
        await reply(f"Updating {app['name']}…")
        try:
            app = await self.service.update_source(uid, key, files=files, git=git, kind=kind, entry=entry,
                                                   overlay=overlay)
        except EntryChoice as choice:
            if not choice.choices:
                raise
            # Remember the source so the answer (a button or a file name) finishes the update.
            source = dict(files=files, git=git, kind=kind)
            self.choosing[uid] = (key, source, choice.choices[:20])
            self.awaiting[uid] = ("entry", key)
            await reply("Which file starts the app? Choose it or send its name. The current version keeps running.",
                        reply_markup=keyboard(*[[(name, f"entry {key} {i}")] for i, name in
                                                enumerate(choice.choices[:20])], [("Cancel", "show " + key)]))
            return
        await self._detail(app, reply, "✅ New version saved" + (" and the app restarted" if app["started"] else "")
                           + ". The previous one is in Versions.")

    async def _awaited_text(self, uid, text, reply):
        mode, key = self.awaiting.pop(uid)
        if mode == "entry":
            key, source, choices = self.choosing.get(uid, (key, None, []))
            name = text.strip().split("/")[-1]
            if source is None or name not in choices:
                self.awaiting[uid] = (mode, key)
                raise Problem("Choose one of: " + ", ".join(choices) + ". Or /cancel.")
            self.choosing.pop(uid, None)
            await self._replace(uid, key, reply, **source, entry=name)
            return
        if mode == "pip":
            packages = [p for p in re.split(r"[\s,]+", text.strip()) if p]
            app = self.service.view(self.accounts.app(uid, key))
            await reply("Saving packages…" + (" The app restarts and installs them." if app["started"] else ""))
            await self._detail(await self.service.add_packages(uid, key, packages), reply,
                               "✅ Added to requirements.txt: " + " ".join(packages))
            return
        link = GITHUB.match(text.strip())
        if link:
            rest = text.strip()[link.end():].split()
            kind = "npm" if rest[:1] == ["npm"] else None
            entry = rest[0] if rest and rest[0].endswith(".py") else None
            await reply("Downloading the repository…")
            await self._replace(uid, key, reply, git={"url": link.group(0)}, kind=kind, entry=entry)
            return
        try:
            compile(text, "main.py", "exec")
        except (SyntaxError, ValueError) as exc:
            self.awaiting[uid] = (mode, key)
            raise Problem(f"That is not valid Python ({exc.__class__.__name__}: {exc}). "
                          "Send the code, a file or a GitHub link, or /cancel.") from exc
        await self._replace(uid, key, reply, files={"main.py": text}, kind="python", script=True)


def application(token: str, cabinet: Cabinet) -> Application:
    """Keep checkout responsive during Docker calls and downloads."""
    app = Application.builder().token(token).concurrent_updates(16).build()
    app.add_handler(TypeHandler(Update, cabinet.handle))
    return app
