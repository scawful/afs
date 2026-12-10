"""A no-network example of the source-provider extension contract."""

from afs.sources.models import ContextSourceRecord


class ExampleWorkTasks:
    name = "example_work_tasks"
    kinds = ("task",)

    def status(self) -> dict[str, bool | str]:
        return {"ok": True, "source": "fixture"}

    def sync(self, *, query: str = "", limit: int = 50) -> list[ContextSourceRecord]:
        follow_up = ContextSourceRecord(
            id="kickoff-review",
            kind="task",
            title="Review kickoff notes",
            body="Confirm the owner and due date for the next project milestone.",
            provider=self.name,
            source="example_work",
        )
        if limit <= 0 or query.casefold() not in follow_up.title.casefold():
            return []
        return [follow_up]


def register_context_source_provider() -> ExampleWorkTasks:
    return ExampleWorkTasks()
