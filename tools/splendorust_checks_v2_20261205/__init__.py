"""Cheaper checks v2 (5 Dec 2026): option A0 of docs/engineering/splendorust_check_overhead_brief_20261205.md.

- reads.py: equivalents of the frozen R2 read helpers without the 256 MiB read request.
- placement.py: check work on performance cores.
- guard.py: read-only guard for qualification processes.
- qualify.py: read-only qualification on saved R2 evidence (equivalence, fault cases).
"""
