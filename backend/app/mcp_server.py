
import json
from typing import Literal

from mcp.server.mcpserver import MCPServer

from app.services.task_service import update_task as update_task_service, delete_task as delete_task_service
from app.services.rag_service import search_documents as retrieve_documents

from app.schemas import TaskCreate
from app.database import SessionLocal
from app.models import Task


mcp = MCPServer("Personal AI Operations Agent")


@mcp.tool()
def list_tasks(
    completed: bool | None = None,
    limit: int = 20,
) -> str:
    """List saved tasks, optionally filtering by completion status.

    Args:
        completed: True for completed tasks, False for pending tasks,
            or None for all tasks.
        limit: Maximum number of tasks to return, between 1 and 100.
    """
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")

    db = SessionLocal()

    try:
        query = db.query(Task)

        if completed is not None:
            query = query.filter(Task.completed == completed)

        tasks = query.order_by(Task.id.desc()).limit(limit).all()

        results = [
            {
                "id": task.id,
                "title": task.title,
                "description": task.description,
                "priority": task.priority,
                "completed": task.completed,
                "created_at": (
                    task.created_at.isoformat()
                    if task.created_at
                    else None
                ),
            }
            for task in tasks
        ]

        return json.dumps(results)

    finally:
        db.close()


@mcp.tool()
def create_task(
    title: str,
    priority: Literal["low", "medium", "high"] = "medium",
    description: str | None = None,
) -> str:
    """Create and save a task in the personal task database."""
    task_data = TaskCreate.model_validate(
        {
            "title": title,
            "priority": priority,
            "description": description,
        }
    )

    db = SessionLocal()

    try:
        task = Task(**task_data.model_dump())
        db.add(task)
        db.commit()
        db.refresh(task)

        return json.dumps(
            {
                "ok": True,
                "id": task.id,
                "title": task.title,
                "priority": task.priority,
                "completed": task.completed,
            }
        )
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@mcp.tool()
def update_task(
    task_id: int,
    title: str | None = None,
    description: str | None = None,
    priority: Literal["low", "medium", "high"] | None = None,
    completed: bool | None = None,
) -> str:
    """Update an existing task.

    Use this tool when the user wants to modify a saved task.
    Requires the exact task ID.

    Args:
        task_id: ID of the task to update.
        title: New task title, if requested.
        description: New task description, if requested.
        priority: New priority: low, medium, or high.
        completed: True to mark complete, False to mark pending.
    """
    db = SessionLocal()

    try:
        task = update_task_service(
            db=db,
            task_id=task_id,
            title=title,
            description=description,
            priority=priority,
            completed=completed,
        )

        if task is None:
            return json.dumps({
                "ok": False,
                "error": f"Task with ID {task_id} was not found.",
            })

        return json.dumps({
            "ok": True,
            "id": task.id,
            "title": task.title,
            "description": task.description,
            "priority": task.priority,
            "completed": task.completed,
        })

    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@mcp.tool()
def delete_task(
    task_id: int,
    confirm: bool = False,
) -> str:
    """Delete an existing task.

    Only execute when the user explicitly confirms deletion.

    Args:
        task_id: Exact ID of the task to delete.
        confirm: Must be True after explicit user confirmation.
    """
    if not confirm:
        return json.dumps({
            "ok": False,
            "confirmation_required": True,
            "message": "Please confirm before deleting this task.",
        })

    db = SessionLocal()

    try:
        task = delete_task_service(db=db, task_id=task_id)

        if task is None:
            return json.dumps({
                "ok": False,
                "error": f"Task with ID {task_id} was not found.",
            })

        return json.dumps({
            "ok": True,
            "deleted_task": {
                "id": task.id,
                "title": task.title,
                "priority": task.priority,
            },
        })

    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@mcp.tool()
async def search_documents(query: str, top_k: int = 5) -> str:
    """Search uploaded documents for passages relevant to a question.

    Use this tool when the user asks about information in their uploaded
    PDFs or personal knowledge base. Returns relevant passages with
    filenames and page numbers. This tool does not modify documents.
    """
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if not 1 <= top_k <= 5:
        raise ValueError("top_k must be between 1 and 5.")

    matches = await retrieve_documents(query=query, top_k=top_k)

    return json.dumps(
        {
            "query": query,
            "result_count": len(matches),
            "matches": matches,
        },
        ensure_ascii=False,
    )


if __name__ == "__main__":
    mcp.run(
        transport="streamable-http",
        host="127.0.0.1",
        port=8001,
    )
