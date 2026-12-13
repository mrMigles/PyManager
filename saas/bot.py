"""Private Telegram cabinet and Stars checkout."""
import asyncio
import hashlib
import logging
from datetime import datetime, timezone

from telegram import InlineKeyboardButton as Button, InlineKeyboardMarkup, LabeledPrice, Update
from telegram.ext import Application, TypeHandler

from .accounts import Problem
from .engine import MAX_SOURCE, unpack
from .service import Service


def keyboard(*rows) -> InlineKeyboardMarkup:
    """Convert rows of (title, action) pairs into callback buttons."""
    return InlineKeyboardMarkup([[Button(title, callback_data=data) for title, data in row] for row in rows])


class Cabinet:
    """Only the private chat's Telegram user ID determines identity."""

    def __init__(self, service: Service, support: str, terms: str = ""):
        self.service, self.support = service, support
        self.accounts = service.accounts
        if terms and not terms.startswith("https://"):
            raise ValueError("TERMS_URL must use HTTPS")
        self.terms = terms
        self.version = hashlib.sha256(terms.encode()).hexdigest()[:16]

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
            parts = (cb.data if cb else msg.text or "/help").split()
            command, *args = parts or ["/help"]
            command = command.split("@")[0].lstrip("/")
            reply = msg.reply_text
            render = cb.edit_message_text if cb else reply
            if command == "start" and args == ["plans"]:
                command = "plans"
            if command in ("start", "menu", "list"):
                await self._home(uid, render)
            elif command == "paysupport":
                await reply("Payment help and refunds: " + self.support)
            elif command == "terms":
                await reply(self.terms or "Sales are disabled.")
            elif command == "web":
                if not self.service.api_host:
                    raise Problem("Use /token to sign in on the local dashboard.")
                ticket = self.accounts.ticket(uid, now)
                await reply("Private sign-in link. Valid once for two minutes. Do not share it.\n"
                            f"https://{self.service.api_host}/#login={ticket}",
                            disable_web_page_preview=True, protect_content=True)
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
            elif command in ("show", "startapp", "stop", "restart", "logs", "stats", "remove", "delete") and len(args) == 1:
                key = args[0]
                app = self.service.view(self.accounts.app(uid, key))
                if command == "remove":
                    await render(f"Delete {app['name']} permanently with its source, versions, /app data"
                                 + (" and its PostgreSQL database" if app["postgres"] else "") + "?",
                                 reply_markup=keyboard([("Delete", "delete " + key), ("Cancel", "show " + key)]))
                elif command in ("logs", "stats"):
                    result = await self.service.action(uid, key, command)
                    await reply((result.get("logs", str(result)) or "No output")[-3500:])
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
                             "/git name https://github.com/owner/repo [entry.py | npm] [port]\n"
                             "Add /tree/branch/folder to the URL for a branch or subfolder.\n"
                             "/docker name image-alias [port]\nImages: "
                             + (", ".join(sorted(self.service.engine.images)) or "none") +
                             "\nUse the API for environment variables. /token rotates the key, /revoke disables it."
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

    async def _detail(self, app, reply):
        key = app["id"]
        text = f"{app['name']} • {app['kind']} • {app['state']}\n{key}"
        if app["url"]:
            text += "\n" + app["url"]
        git = app["git"]
        if git:
            text += (f"\nGit: {git['url']}" + (f" @ {git['branch']}" if git["branch"] else "")
                     + (f" /{git['path']}" if git["path"] else ""))
        text += "\nPostgreSQL: " + ("on" if app["postgres"] else "off")
        extra = [("Versions", "versions " + key), ("DB off" if app["postgres"] else "DB on", "pg " + key)]
        if git:
            extra.insert(0, ("Sync from Git", "sync " + key))
        await reply(text, reply_markup=keyboard(
            [("Start", "startapp " + key), ("Stop", "stop " + key), ("Restart", "restart " + key)],
            [("Logs", "logs " + key), ("Stats", "stats " + key)], extra,
            [("My apps", "menu"), ("Delete", "remove " + key)]))

    async def _create(self, uid, reply, spec, ports):
        if ports:
            if len(ports) != 1 or not ports[0].isascii() or not ports[0].isdigit() or len(ports[0]) > 5:
                raise Problem("Invalid port")
            spec["port"] = int(ports[0])
        await self._detail(await self.service.create(uid, spec), reply)

    async def _upload(self, uid, msg, context):
        doc = msg.document
        if not doc.file_size or doc.file_size > MAX_SOURCE or not doc.file_name:
            raise Problem("Expected a project up to 512 KiB")
        name, *ports = (msg.caption or doc.file_name.rsplit(".", 1)[0]).split() or [""]
        file = await context.bot.get_file(doc.file_id)
        raw = bytes(await file.download_as_bytearray())
        if doc.file_name.endswith(".zip"):
            files = await asyncio.to_thread(unpack, raw)
        elif doc.file_name.endswith(".py"):
            try:
                files = {"main.py": raw.decode()}
            except UnicodeError as exc:
                raise Problem("Use UTF-8 source") from exc
        else:
            raise Problem("Use a .py or .zip file")
        kind = "python" if "main.py" in files else "npm"
        await self._create(uid, msg.reply_text, dict(name=name, kind=kind, files=files), ports)


def application(token: str, cabinet: Cabinet) -> Application:
    """Keep checkout responsive during Docker calls and downloads."""
    app = Application.builder().token(token).concurrent_updates(16).build()
    app.add_handler(TypeHandler(Update, cabinet.handle))
    return app
