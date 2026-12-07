"""
One rule for money a person records: above RESOLVER_OWNER_APPROVAL_ABOVE, only the
account owner. It covers bank-line buttons (measured by the bank amount), marking an
invoice paid by hand (by the invoice total) and applying on-account credit. An API key
acts as a bookkeeper. Automatic exact matches are not covered: nobody records those,
and they happen only when the bank amount fits exactly one invoice.

(The setting keeps its older name: it started with the Reconciliation Resolver.)
"""

from decimal import Decimal

from app.core import config
from app.models.models import User, UserRole


def limit() -> Decimal:
    return config.RESOLVER_OWNER_APPROVAL_ABOVE


def needs_owner(amount, user: User) -> bool:
    return user.role != UserRole.owner and abs(Decimal(amount)) > limit()
