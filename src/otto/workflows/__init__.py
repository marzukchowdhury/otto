"""Reusable workflows: YAML specs that turn a few inputs into a well-specified task."""

from otto.workflows.loader import (
    Workflow,
    WorkflowInput,
    draft_workflow,
    list_workflows,
    load_workflow,
)

__all__ = ["Workflow", "WorkflowInput", "draft_workflow", "list_workflows", "load_workflow"]
