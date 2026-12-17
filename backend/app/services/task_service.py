from typing import Literal

from sqlalchemy.orm import Session

from app.models import Task
from app.schemas import TaskCreate


def create_task(db: Session, task_data: TaskCreate) -> Task:
    """Validate upstream, then save a task and return the saved record."""
    task = Task(**task_data.model_dump())

    db.add(task)
    db.commit()
    db.refresh(task)

    return task


def update_task(
    db: Session,
    task_id: int,
    title: str | None = None,
    description: str | None = None,
    priority: Literal["low", "medium", "high"] | None = None,
    completed: bool | None = None,
) -> Task | None:
    """Update an existing task and return the updated record."""

    if (
        title is None
        and description is None
        and priority is None
        and completed is None
    ):
        raise ValueError("At least one field must be provided.")

    task = db.query(Task).filter(Task.id == task_id).first()

    if task is None:
        return None

    if title is not None:
        if not title.strip():
            raise ValueError("Task title cannot be empty.")
        if len(title) > 200:
            raise ValueError("Task title cannot exceed 200 characters.")
        task.title = title

    if description is not None:
        task.description = description

    if priority is not None:
        task.priority = priority

    if completed is not None:
        task.completed = completed

    try:
        db.commit()
        db.refresh(task)
        return task
    except Exception:
        db.rollback()
        raise


def delete_task(
    db: Session,
    task_id: int,
) -> Task | None:
    """Delete an existing task by ID."""

    task = db.query(Task).filter(Task.id == task_id).first()

    if task is None:
        return None

    try:
        db.delete(task)
        db.commit()
        return task
    except Exception:
        db.rollback()
        raise
