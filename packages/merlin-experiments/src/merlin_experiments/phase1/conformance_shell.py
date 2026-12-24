"""Split a recorded shell command into the simple commands it runs, without executing it.

Authors batch work: loops, subshells, pipelines, ``$(...)`` and heredocs in one call. Reading only the
outermost program hides honest work; searching the text credits a quoted mention. This splitter is
quote-aware, so an argument, a heredoc body or a comment never becomes a command. Input it cannot
follow yields no commands at all.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from pathlib import Path

_SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}
_KEYWORDS = {"if", "then", "else", "elif", "do", "while", "until", "!", "{", "time", "nohup"}
_MAX_DEPTH = 4


class _Unreadable(Exception):
    """The text is not in the supported subset."""


@dataclass
class Command:
    """One simple command: its words, the files it redirects output to, and its heredoc body."""

    words: list[str] = field(default_factory=list)
    writes: list[str] = field(default_factory=list)
    stdin: str | None = None

    @property
    def argv(self) -> list[str]:
        """Words from the program on, without shell keywords, ``env`` assignments and ``timeout``."""
        words = list(self.words)
        while words and words[0] in _KEYWORDS:
            words.pop(0)
        if words and words[0] == "env":
            words.pop(0)
        while words and "=" in words[0] and not words[0].startswith(("/", "./")):
            words.pop(0)
        if words and words[0] == "timeout":
            words = words[2:]
        return words

    @property
    def program(self) -> str:
        argv = self.argv
        return Path(argv[0]).name if argv else ""


class _Reader:
    def __init__(self, text: str, depth: int):
        self.text, self.depth, self.at = text, depth, 0
        self.commands: list[Command] = []
        self.current = Command()
        self.word: list[str] | None = None
        self.redirect: str | None = None  # the operator still waiting for its target
        self.heredocs: list[tuple[Command, bool]] = []
        self.delimiters: list[str] = []

    def peek(self, offset: int = 0) -> str:
        return self.text[self.at + offset : self.at + offset + 1]

    def add(self, text: str) -> None:
        if self.word is None:
            self.word = []
        self.word.append(text)

    def end_word(self) -> None:
        if self.word is None:
            return
        word, self.word = "".join(self.word), None
        if self.redirect is None:
            self.current.words.append(word)
            return
        operator, self.redirect = self.redirect, None
        if operator.startswith("<<") and operator != "<<<":
            self.heredocs.append((self.current, operator == "<<-"))
            self.delimiters.append(word)
        elif ">" in operator:
            self.current.writes.append(word)

    def end_command(self) -> None:
        self.end_word()
        if self.redirect is not None:
            raise _Unreadable
        if self.current.words or self.current.writes:
            self.commands.append(self.current)
        self.current = Command()

    def nested(self, text: str) -> None:
        self.commands.extend(_read(text, self.depth + 1))

    def substitution(self) -> str:
        """Consume ``$(...)`` at the cursor and read the commands inside it."""
        start = self.at
        self.at += 2
        arithmetic = self.peek() == "("
        depth, quote = 1, ""
        while depth:
            char = self.peek()
            if not char:
                raise _Unreadable
            if char == "\\" and quote != "'":
                self.at += 1
            elif quote:
                quote = "" if char == quote else quote
            elif char in "'\"":
                quote = char
            else:
                depth += (char == "(") - (char == ")")
            self.at += 1
        if not arithmetic:
            self.nested(self.text[start + 2 : self.at - 1])
        return self.text[start : self.at]

    def backtick(self) -> str:
        end = self.text.find("`", self.at + 1)
        if end < 0:
            raise _Unreadable
        whole = self.text[self.at : end + 1]
        self.nested(whole[1:-1])
        self.at = end + 1
        return whole

    def double_quoted(self) -> None:
        self.add("")
        self.at += 1
        while (char := self.peek()) != '"':
            if not char:
                raise _Unreadable
            if char == "\\" and self.peek(1) in ("$", "`", '"', "\\", "\n"):
                self.add("" if self.peek(1) == "\n" else self.peek(1))
                self.at += 2
            elif self.text.startswith("$(", self.at):
                self.add(self.substitution())
            elif char == "`":
                self.add(self.backtick())
            else:
                self.add(char)
                self.at += 1
        self.at += 1

    def single_quoted(self) -> None:
        end = self.text.find("'", self.at + 1)
        if end < 0:
            raise _Unreadable
        self.add(self.text[self.at + 1 : end])
        self.at = end + 1

    def read_heredocs(self) -> None:
        for (command, strip_tabs), delimiter in zip(self.heredocs, self.delimiters):
            body = []
            while self.at < len(self.text):
                line, _, _ = self.text[self.at :].partition("\n")
                self.at += len(line) + 1
                line = line.lstrip("\t") if strip_tabs else line
                if line == delimiter:
                    break
                body.append(line)
            command.stdin = "\n".join(body)
        self.heredocs, self.delimiters = [], []

    def operator(self) -> None:
        """Consume one redirection operator, including a leading descriptor such as ``2>``."""
        if self.word is not None and "".join(self.word).isdigit():
            self.word = None
        self.end_word()
        if self.redirect is not None:
            raise _Unreadable
        operator = next(
            op
            for op in ("<<<", "<<-", "&>>", "<<", ">>", "&>", ">&", ">|", "<&", "<>", ">", "<")
            if self.text.startswith(op, self.at)
        )
        self.at += len(operator)
        if operator in (">&", "<&"):
            # Copies a descriptor (2>&1); it names no file unless a word follows.
            while self.peek().isdigit() or self.peek() == "-":
                self.at += 1
                operator = ""
            if not operator:
                return
        self.redirect = operator

    def run(self) -> list[Command]:
        while char := self.peek():
            if char == "\\":
                if self.peek(1) != "\n":
                    self.add(self.peek(1))
                self.at += 2
            elif char == "'":
                self.single_quoted()
            elif char == '"':
                self.double_quoted()
            elif self.text.startswith("$(", self.at):
                self.add(self.substitution())
            elif char == "`":
                self.add(self.backtick())
            elif self.text.startswith(("<(", ">("), self.at):
                self.add(self.substitution())
            elif char in "<>" or self.text.startswith("&>", self.at):
                self.operator()
            elif char == "\n":
                self.end_command()
                self.at += 1
                self.read_heredocs()
            elif char == "(" and self.word is not None:
                raise _Unreadable  # A function body runs only when called; an array runs nothing.
            elif char in ";|&()":
                self.end_command()
                self.at += 1
            elif char.isspace():
                self.end_word()
                self.at += 1
            elif char == "#" and self.word is None:
                end = self.text.find("\n", self.at)
                self.at = len(self.text) if end < 0 else end
            else:
                self.add(char)
                self.at += 1
        self.end_command()
        return self.commands


def _read(text: str, depth: int) -> list[Command]:
    if depth > _MAX_DEPTH:
        raise _Unreadable
    out = []
    for command in _Reader(text, depth).run():
        argv = command.argv
        script = next(
            (argv[i + 1] for i, word in enumerate(argv[1:-1], 1) if word.startswith("-") and word.endswith("c")), None
        )
        if command.program in _SHELLS and script is not None:
            out.extend(_read(script, depth + 1))
        else:
            out.append(command)
    return out


def tokens(command: str) -> list[str]:
    """The tokens of one simple command without its comments, or none if a quote stays open.

    A quoted ``python -c`` source is one token, so text that is echoed or commented out never becomes a call.
    """
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        return list(lexer)
    except ValueError:
        return []


def commands(text: str) -> list[Command]:
    """Every simple command in ``text``, including those in ``bash -c`` and ``$(...)``."""
    try:
        return _read(text, 0)
    except _Unreadable:
        return []


def python_arguments(command: Command) -> list[str] | None:
    """What follows ``python [-u|-B|-I]``: ``["-c", source]``, ``["script.py", ...]`` or ``[]``."""
    if command.program not in {"python", "python3"}:
        return None
    arguments = command.argv[1:]
    while arguments and arguments[0] in {"-u", "-B", "-I"}:
        arguments.pop(0)
    return arguments


def script_arguments(command: Command, script: str) -> list[str] | None:
    """The arguments given to ``script`` when this command runs it, directly or through Python."""
    arguments = python_arguments(command)
    if arguments is None:
        arguments = command.argv
    if arguments[:1] == ["-m"] and len(arguments) > 1:
        return arguments[2:] if arguments[1].rpartition(".")[2] + ".py" == script else None
    return arguments[1:] if arguments and Path(arguments[0]).name == script else None


def python_sources(text: str) -> tuple[str, ...]:
    """Every inline Python program the command runs: ``-c`` arguments and heredocs."""
    sources = []
    for command in commands(text):
        arguments = python_arguments(command)
        if arguments is None:
            continue
        if arguments[:1] == ["-c"] and len(arguments) > 1:
            sources.append(arguments[1])
        elif command.stdin is not None and (not arguments or arguments[0] == "-"):
            sources.append(command.stdin)
    return tuple(sources)
