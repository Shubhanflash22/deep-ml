import math
import re
import statistics

def flatten_records(records: list, sep: str = ".") -> list:

    def normalize_key(key):
        return str(key).strip().lower().replace(" ", "_").replace("-", "_")

    def parse_value(value):
        if isinstance(value, str):
            value = value.strip()
            lower = value.lower()

            if lower in ("", "null", "none", "nan", "n/a"):
                return None

            if lower == "true":
                return True

            if lower == "false":
                return False

            if re.fullmatch(r"[+-]?\d+", value):
                return int(value)

            if re.search(r"\d", value):
                try:
                    return float(value)
                except ValueError:
                    pass

        if isinstance(value, float) and math.isnan(value):
            return None

        return value

    def flatten(value, path, row):
        if isinstance(value, dict) and value:
            for key, val in value.items():
                flatten(val, path + [normalize_key(key)], row)

        elif isinstance(value, list) and value:
            for i, val in enumerate(value):
                flatten(val, path + [str(i)], row)

        else:
            if isinstance(value, (dict, list)):
                value = None

            row[sep.join(path)] = parse_value(value)

    # Step 1: Flatten each record
    rows = []

    for record in records:
        row = {}

        for key, value in record.items():
            flatten(value, [normalize_key(key)], row)

        rows.append(row)

    # Step 2: Collect all unique columns
    columns = sorted({key for row in rows for key in row})

    # Step 3: Align all rows
    rows = [
        {col: row.get(col, None) for col in columns}
        for row in rows
    ]

    # Step 4: Median imputation
    for col in columns:
        values = [row[col] for row in rows if row[col] is not None]

        if values and all(type(v) in (int, float) for v in values):
            median = float(statistics.median(values))

            for row in rows:
                if row[col] is None:
                    row[col] = median

    return rows