import re


def valid_inn(value: str) -> bool:
    if not re.fullmatch(r"(?:[0-9]{10}|[0-9]{12})", value) or len(set(value)) == 1:
        return False
    digits = list(map(int, value))

    def check(weights):
        return sum(d * w for d, w in zip(digits, weights)) % 11 % 10

    if len(value) == 10:
        return check([2, 4, 10, 3, 5, 9, 4, 6, 8]) == digits[9]
    return (
        check([7, 2, 4, 10, 3, 5, 9, 4, 6, 8]) == digits[10]
        and check([3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8]) == digits[11]
    )
