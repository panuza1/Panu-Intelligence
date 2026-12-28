"""Direct answer extraction. The solver sees only public questions."""
import re
from panu.tasks import number,final_answer


def numeric(value):
    try:
        return str(number(value))
    except (ValueError,ZeroDivisionError):
        return ""


def read_answer(text):
    """Handle explicit numeric markers only. Never guess from a reasoning tail."""
    strict=numeric(final_answer(text))
    if strict:
        return dict(answer=strict,strict=strict,route="strict")
    lines=re.findall(r"(?im)^[ \t*#]*(?:final(?: answer)?|answer)\s*[:=]\s*(.*)$",text)
    boxed=re.findall(r"\\boxed\s*\{([^{}\n]+|\\(?:d?frac)\{-?\d+\}\{\d+\})\}",text)
    if lines:
        value=lines[-1]
        route="normalized"
    elif boxed:
        value=boxed[-1]
        route="boxed"
    elif len(text.strip().splitlines())==1:
        value=text
        route="bare"
    else:
        return dict(answer="",strict="",route="missing")
    value=value.strip().strip("*. \x60$\t").strip()
    value=re.sub(r"\\[()\[\]]","",value)
    value=re.sub(r"\\boxed\{(.+)\}",r"\1",value)
    value=re.sub(r"\\d?frac\{(-?\d+)\}\{(\d+)\}",r"\1/\2",value)
    parsed=numeric(value.strip().strip("*. \x60$\t"))
    return dict(answer=parsed,strict="",route=route if parsed else "invalid")


def old_prompt(q):
    return (q+"\nWrite one arithmetic expression that solves the whole problem, then its numeric result. "
            "Use only numbers, parentheses and + - * / in the expression. Use exactly one equals sign. "
            "Format: FINAL: <expression> = <number>\n"
            "Respond in one line starting with FINAL: and no units, markdown or explanation.")
