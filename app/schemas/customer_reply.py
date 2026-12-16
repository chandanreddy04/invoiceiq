"""
The shape of the answer we ask the AI for when it reads a customer's reply.

Pydantic checks that the AI's answer really has these fields. If it
doesn't, we treat it as "the AI didn't give a usable answer".
"""

from pydantic import BaseModel


class PlannedAction(BaseModel):
    """One tool the AI wants to use."""
    tool: str                  # which tool, for example "record_promise"
    invoice_number: str = ""   # which invoice it is about, if any
    date: str = ""             # a date in YYYY-MM-DD form, only for record_promise
    note: str = ""             # a short note, for example the reason for a dispute


class ReplyPlan(BaseModel):
    """What the AI thinks the reply means, and what it wants to do about it."""
    category: str              # what kind of reply it is, for example "dispute"
    summary: str               # one sentence describing the reply
    actions: list[PlannedAction] = []
