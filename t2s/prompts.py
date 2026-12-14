"""Prompt and output format for Text-to-SQL.

    <reasoning>
    Tables: orders, customers
    brief plan: joins, filters, grouping, ordering
    </reasoning>
    <sql>
    SELECT ...
    </sql>
"""
import re

SYSTEM = """You are an expert SQLite developer. Given a database schema and a question, write one SQLite query that answers the question.

Respond in exactly this format:
<reasoning>
Tables: <the tables your query uses, comma-separated>
<a brief plan: which joins, filters, grouping and ordering the question needs>
</reasoning>
<sql>
<one SQLite query, nothing else>
</sql>

Keep the reasoning short. Select only the columns the question asks for."""


def user_message(schema: str, question: str) -> str:
    return f"Database schema:\n{schema}\n\nQuestion: {question}"


def render(tokenizer, schema: str, question: str) -> str:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(schema, question)}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_SQL_RE = re.compile(r"<sql>(.*?)</sql>", re.S)
_FENCE_RE = re.compile(r"^```(?:sql|sqlite)?\s*|\s*```$", re.I)
_STRICT_RE = re.compile(r"^\s*<reasoning>\s*Tables:(.*?)\n.*?</reasoning>\s*<sql>(.*?)</sql>\s*$", re.S | re.I)


def parse(text: str) -> dict:
    """{sql, well_formed, stated_tables}. sql is the last <sql> block (code fences stripped), or None."""
    text = _THINK_RE.sub("", text)
    blocks = _SQL_RE.findall(text)
    sql = _FENCE_RE.sub("", blocks[-1].strip()).strip().rstrip(";").strip() if blocks else None
    strict = _STRICT_RE.match(text)
    stated = None
    if strict:
        stated = {t.strip().strip('"`').lower() for t in strict.group(1).split(",") if t.strip()}
    return {"sql": sql or None, "well_formed": bool(strict) and len(blocks) == 1 and bool(sql), "stated_tables": stated}


def format_completion(reasoning: str, sql: str) -> str:
    return f"<reasoning>\n{reasoning.strip()}\n</reasoning>\n<sql>\n{sql.strip()}\n</sql>"
