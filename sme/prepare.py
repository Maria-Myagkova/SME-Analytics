import hashlib
import re
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
from python_calamine import CalamineWorkbook

from sme.validation import valid_inn

URL = "https://raw.githubusercontent.com/xTravisBickley/construction-sme-eda/5e0acbf90c736bd5507829924d9e8c0b19d51b37/datasets/Registry.xlsx"
DIGEST = "186013e97dd2b8585a8b1e9fb0e520f447ecf4576a16b3481fc82e593ac82ac3"
TYPES = {
    "Микропредприятие": "Микро",
    "Малое предприятие": "Малое",
    "Среднее предприятие": "Среднее",
}
CODES = {"41.20": "41.20", "41.2": "41.20", "41.10": "41.10", "41": "41"}
COLUMNS = ["region", "activity", "form", "year", "license", "category"]


def legal_form(name):
    value = name.upper().strip()
    if "ОБЩЕСТВО С ОГРАНИЧЕННОЙ ОТВЕТСТВЕННОСТЬЮ" in value or re.match(
        r"^ООО\b", value
    ):
        return "ООО"
    if "АКЦИОНЕРНОЕ ОБЩЕСТВО" in value or re.match(r"^(ПАО|ОАО|ЗАО|АО)\b", value):
        return "АО"
    return "Иное"


class Registry:
    def __init__(self):
        self.seen = set()
        self.stats = Counter()

    def parse(self, row):
        if row[2] != "Юридическое лицо":
            self.stats["ИП и другие типы"] += 1
            return
        if row[13] or row[3] not in TYPES:
            self.stats["Вне действующих МСП"] += 1
            return
        inn = str(row[5])
        if len(inn) != 10 or not valid_inn(inn):
            self.stats["Некорректный ИНН"] += 1
            return
        if inn in self.seen:
            self.stats["Дубликат"] += 1
            return
        code = CODES.get(row[6].split(" ")[0])
        if not code or not row[7] or row[17] not in ("Да", "Нет"):
            self.stats["Пропуск или неизвестный код"] += 1
            return
        try:
            year = datetime.strptime(row[12], "%d.%m.%Y").year
        except ValueError:
            self.stats["Ошибка даты"] += 1
            return
        self.seen.add(inn)
        self.stats["В выборке"] += 1
        return row[7], code, legal_form(row[1]), str(year), row[17], TYPES[row[3]]

    def build(self, path):
        with open(path, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
                raise ValueError("Исходный файл отличается от среза 15.04.2024")
        sheet = CalamineWorkbook.from_path(str(path)).get_sheet_by_index(0)
        rows = iter(sheet.iter_rows())
        for _ in range(3):
            next(rows)
        data = pd.DataFrame(
            (r for row in rows if (r := self.parse(row))), columns=COLUMNS
        )
        if data.empty:
            raise ValueError("Нет подходящих записей")
        Path("data").mkdir(exist_ok=True)
        data.sample(frac=1, random_state=42).to_csv(
            "data/companies.csv.gz",
            index=False,
            lineterminator="\n",
            compression={"method": "gzip", "mtime": 0},
        )
        pd.Series(self.stats, name="count").to_csv("data/selection.csv")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        path = (
            sys.argv[1]
            if len(sys.argv) > 1
            else urlretrieve(URL, Path(tmp) / "source.xlsx")[0]
        )
        registry = Registry()
        registry.build(path)
        print(registry.stats)
