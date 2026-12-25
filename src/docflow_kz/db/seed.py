from __future__ import annotations

import asyncio

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from docflow_kz.db.models import (
    PolicyClauseRow,
    VendorRow,
    get_session_factory,
    init_db,
    is_db_seeded,
    mark_db_seeded,
)

_SEED_LOCKS: dict[tuple[str, int], asyncio.Lock] = {}

SYNTHETIC_VENDORS: list[dict[str, object]] = [
    {
        "bin": "240140000101",
        "legal_name": "ТОО «СтепьТех Сервис»",
        "status": "active",
        "risk_flag": False,
        "region": "Астана",
    },
    {
        "bin": "240240000202",
        "legal_name": "ТОО «АстанаЛогистик Прототип»",
        "status": "active",
        "risk_flag": False,
        "region": "Астана",
    },
    {
        "bin": "240340000303",
        "legal_name": "ТОО «ҚазБұлт Шешімдері»",
        "status": "active",
        "risk_flag": False,
        "region": "Алматы",
    },
    {
        "bin": "240440000404",
        "legal_name": "ТОО «Сарыарқа Инжиниринг Тест»",
        "status": "active",
        "risk_flag": False,
        "region": "Қарағанды",
    },
    {
        "bin": "240540000505",
        "legal_name": "ТОО «НұрДата Лаборатория»",
        "status": "active",
        "risk_flag": False,
        "region": "Алматы",
    },
    {
        "bin": "240640000606",
        "legal_name": "ТОО «АлтынКод Системс»",
        "status": "active",
        "risk_flag": False,
        "region": "Шымкент",
    },
    {
        "bin": "240740000707",
        "legal_name": "ТОО «Есіл Инфрақұрылым»",
        "status": "active",
        "risk_flag": False,
        "region": "Астана",
    },
    {
        "bin": "240840000808",
        "legal_name": "ТОО «ДолгСтрой Тест»",
        "status": "tax_debt",
        "risk_flag": True,
        "region": "Ақтөбе",
    },
    {
        "bin": "240940000909",
        "legal_name": "ТОО «Кешіктіру Сервис»",
        "status": "tax_debt",
        "risk_flag": True,
        "region": "Павлодар",
    },
    {
        "bin": "241040001010",
        "legal_name": "ТОО «ФантомПоставка Тест»",
        "status": "suspended",
        "risk_flag": True,
        "region": "Атырау",
    },
]

SYNTHETIC_POLICIES: list[dict[str, str]] = [
    {
        "id": "POL-001",
        "title": "Точность ставки НДС и арифметическая сверка",
        "body": (
            "Стандартная ставка НДС в РК составляет 12%. Каждая строка АВР/счета-фактуры, "
            "подытог, сумма НДС и итоговая сумма должны совпадать с точностью до 0.05 KZT. "
            "При любом расхождении документ направляется на обязательную проверку."
        ),
        "keywords": "ндс vat 12% математика сумма итог line_total subtotal grand_total сверка",
    },
    {
        "id": "POL-002",
        "title": "Проверка БИН и статуса контрагента в реестре",
        "body": (
            "Перед согласованием платежа или АВР обязательна проверка БИН контрагента. "
            "Работа со статусом 'suspended' или неизвестным БИН блокируется (reject). "
            "Статус 'tax_debt' помечается как повышенный риск и требует ручного эскалирования."
        ),
        "keywords": "бин bin контрагент реестр vendor status active tax_debt suspended риск",
    },
    {
        "id": "POL-003",
        "title": "Лимит единоличного согласования 5 000 000 KZT",
        "body": (
            "Максимальный порог единоличного утверждения одного документа составляет "
            "5 000 000 KZT (включая НДС). Документы свыше указанной суммы требуют "
            "дополнительного согласования финансового директора и службы комплаенс."
        ),
        "keywords": "лимит порог 5000000 5 млн согласование approve threshold сумма cfo kzt",
    },
    {
        "id": "POL-004",
        "title": "Запрет односторонней неустойки выше 0.5% в день",
        "body": (
            "Договорные условия, предусматривающие одностороннюю неустойку, пеню или штраф "
            "более 0.5% от суммы за каждый день просрочки, запрещены корпоративной политикой "
            "и подлежат отклонению на юридическое согласование."
        ),
        "keywords": "неустойка пеня штраф 0.5% договор penalty contract односторонняя просрочка",
    },
    {
        "id": "POL-005",
        "title": "Ограничение автопродления и 100% предоплаты",
        "body": (
            "Запрещается включать в договоры автоматическое продление (lock-in) на срок "
            "более 12 месяцев без права одностороннего уведомления, а также несогласованную "
            "100% предоплату без банковской гарантии или отдельного решения правления."
        ),
        "keywords": "автопродление auto-renewal 12 месяцев lock-in предоплата 100% prepayment",
    },
    {
        "id": "POL-006",
        "title": "Защита персональных данных по Закону РК 94-V",
        "body": (
            "В соответствии с Законом РК «О персональных данных и их защите» № 94-V "
            "перед передачей документа во внешние или LLM-сервисы все ИИН, номера IBAN "
            "и банковские карты (PAN) должны быть обязательно замаскированы."
        ),
        "keywords": "94-v персональные данные pii иин iin iban карта pan маскирование redaction",
    },
]


async def seed_database(
    db_url: str,
    *,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> None:
    """Create tables and idempotently upsert synthetic KZ vendors and policies."""
    await init_db(db_url)
    factory = session_factory or get_session_factory(db_url)
    async with factory() as session:
        for vendor in SYNTHETIC_VENDORS:
            await session.merge(
                VendorRow(
                    bin=str(vendor["bin"]),
                    legal_name=str(vendor["legal_name"]),
                    status=str(vendor["status"]),
                    risk_flag=bool(vendor["risk_flag"]),
                    region=str(vendor["region"]),
                )
            )
        for policy in SYNTHETIC_POLICIES:
            await session.merge(
                PolicyClauseRow(
                    id=policy["id"],
                    title=policy["title"],
                    body=policy["body"],
                    keywords=policy["keywords"],
                )
            )
        await session.commit()
    mark_db_seeded(db_url)


async def ensure_database_seeded(
    db_url: str,
    *,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> None:
    """Seed db_url at most once per process without running per-query COUNT(*) checks."""
    if is_db_seeded(db_url):
        return
    loop_id = id(asyncio.get_running_loop())
    lock = _SEED_LOCKS.setdefault((db_url, loop_id), asyncio.Lock())
    async with lock:
        if is_db_seeded(db_url):
            return
        await seed_database(db_url, session_factory=session_factory)
