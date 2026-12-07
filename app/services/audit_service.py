"""
One place to write an audit entry from outside the web layer (the JSON API
uses it; app/web/routes.py has its own equivalent helper). Commits.
"""

import json

from sqlalchemy.orm import Session

from app.models.models import AuditLog


def record(db: Session, entity_type: str, entity_id: int, action: str, performed_by: str, details: dict | None = None) -> None:
    db.add(AuditLog(
        entity_type=entity_type, entity_id=entity_id, action=action, performed_by=performed_by,
        details_json=json.dumps(details) if details else None,
    ))
    db.commit()
