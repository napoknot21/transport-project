"""
Console messages.

[*] information    [+] success / stable    [-] unstable / divergent    [!] error
"""
from __future__ import annotations

import sys


def info (text : str) -> None :
    """
    Print an information message.
    """
    print(f"[*] {text}")


def result (text : str, ok : bool) -> None :
    """
    Print a result, marked [+] if ok and [-] otherwise.
    """
    mark = "[+]" if ok else "[-]"

    print(f"{mark} {text}")


def error (text : str) -> None :
    """
    Print an error message on stderr, after everything already printed.
    """
    sys.stdout.flush()
    print(f"[!] {text}", file=sys.stderr, flush=True)
