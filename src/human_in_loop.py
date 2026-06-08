"""
Week 8 Feature 1: Human-in-the-Loop (HITL) System.
Provides pause-points where user can approve/reject/modify agent outputs
before the pipeline continues. Works in both CLI (interactive) and
Streamlit (session_state-based) modes.
"""
import json
import os
from datetime import datetime
from typing import Any, Dict, Optional, Callable


class HumanReviewRequest:
    """Represents a pending review request from an agent."""

    def __init__(self, agent_name: str, output: Dict, summary: str):
        self.agent_name = agent_name
        self.output = output
        self.summary = summary
        self.created_at = datetime.now().isoformat()
        self.status = "pending"      # pending | approved | rejected | modified
        self.reviewer_note = ""
        self.modified_output = None  # if reviewer changes something

    def approve(self, note: str = ""):
        self.status = "approved"
        self.reviewer_note = note

    def reject(self, note: str = ""):
        self.status = "rejected"
        self.reviewer_note = note

    def modify(self, modified_output: Dict, note: str = ""):
        self.status = "modified"
        self.modified_output = modified_output
        self.reviewer_note = note

    def get_final_output(self) -> Dict:
        """Return modified output if reviewer changed it, else original."""
        if self.status == "modified" and self.modified_output:
            return self.modified_output
        return self.output

    def to_dict(self) -> Dict:
        return {
            "agent_name": self.agent_name,
            "summary": self.summary,
            "created_at": self.created_at,
            "status": self.status,
            "reviewer_note": self.reviewer_note,
            "has_modification": self.modified_output is not None
        }


class HITLManager:
    """
    Manages human-in-the-loop checkpoints across the pipeline.

    Usage (CLI):
        hitl = HITLManager(mode="cli", agents_requiring_review=["ml_engineer", "strategist"])
        decision = hitl.request_review("ml_engineer", output, summary)
        if decision == "rejected":
            ...

    Usage (Streamlit):
        hitl = HITLManager(mode="streamlit")
        hitl.request_review("ml_engineer", output, summary)
        # UI handles approval via session_state
    """

    def __init__(
        self,
        mode: str = "auto",
        agents_requiring_review: list = None,
        log_path: str = "outputs/hitl_log.json"
    ):
        self.mode = mode
        self.agents_requiring_review = set(agents_requiring_review or [])
        self.log_path = log_path
        self.review_history: list[HumanReviewRequest] = []
        self._pending: Optional[HumanReviewRequest] = None

    def requires_review(self, agent_name: str) -> bool:
        """Check if this agent needs human review."""
        return agent_name in self.agents_requiring_review

    def request_review(self, agent_name: str, output: Dict, summary: str) -> str:
        """
        Pause pipeline and request human review.

        Returns:
            "approved" | "rejected" | "modified"
        """
        req = HumanReviewRequest(agent_name, output, summary)
        self._pending = req

        if self.mode == "cli":
            decision = self._cli_review(req)
        elif self.mode == "streamlit":
            # In Streamlit mode, we store the request and return pending
            # The UI will resolve it via session_state
            decision = "approved"  # default: auto-approve in streamlit unless overridden
        else:
            # Auto mode: auto-approve always (non-interactive pipelines)
            decision = "approved"
            req.approve("Auto-approved (non-interactive mode)")

        self.review_history.append(req)
        self._save_log()
        return decision

    def _cli_review(self, req: HumanReviewRequest) -> str:
        """Interactive CLI review prompt."""
        print("\n" + "=" * 60)
        print(f"⏸  HUMAN REVIEW REQUIRED — {req.agent_name.upper()}")
        print("=" * 60)
        print(req.summary)
        print("-" * 60)
        print("Options:")
        print("  [A] Approve and continue")
        print("  [R] Reject and retry agent")
        print("  [S] Skip review (auto-approve)")
        print("-" * 60)

        while True:
            choice = input("Your decision [A/R/S]: ").strip().upper()
            if choice == "A":
                note = input("Optional note (Enter to skip): ").strip()
                req.approve(note)
                print("✓ Approved. Continuing pipeline...")
                return "approved"
            elif choice == "R":
                note = input("Reason for rejection: ").strip()
                req.reject(note)
                print("✗ Rejected. Agent will retry...")
                return "rejected"
            elif choice == "S":
                req.approve("Skipped by user")
                print("→ Skipped. Continuing...")
                return "approved"
            else:
                print("Invalid choice. Enter A, R, or S.")

    def get_review_summary(self) -> Dict:
        """Return audit trail of all reviews."""
        return {
            "total_reviews": len(self.review_history),
            "approved": sum(1 for r in self.review_history if r.status == "approved"),
            "rejected": sum(1 for r in self.review_history if r.status == "rejected"),
            "modified": sum(1 for r in self.review_history if r.status == "modified"),
            "reviews": [r.to_dict() for r in self.review_history]
        }

    def _save_log(self):
        """Persist review log to disk."""
        try:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
            with open(self.log_path, "w") as f:
                json.dump(self.get_review_summary(), f, indent=2)
        except Exception:
            pass

    def build_cli_summary(self, agent_name: str, output: Dict) -> str:
        """Build a human-readable summary of agent output for review."""
        data = output.get("data", {})
        lines = [f"Agent: {agent_name}", f"Output type: {output.get('type', 'unknown')}"]

        if agent_name == "data_engineer":
            lines += [
                f"  Quality Score : {data.get('quality_score', 0):.1f}/100",
                f"  Rows          : {data.get('row_count', 0):,}",
                f"  Columns       : {data.get('column_count', 0)}",
                f"  Rows Dropped  : {data.get('rows_dropped', 0)}",
            ]
        elif agent_name == "ml_engineer":
            metrics = data.get("metrics", {})
            lines += [
                f"  Problem Type  : {data.get('problem_type', 'N/A')}",
                f"  Best Model    : {data.get('model_name', 'N/A')}",
                f"  CV Score      : {data.get('cv_score', 0):.4f}",
            ]
            for k, v in metrics.items():
                lines.append(f"  {k.upper():12s}: {v:.4f}")
        elif agent_name == "strategist":
            lines += [
                f"  Insights      : {len(data.get('insights', []))}",
                f"  Recs          : {len(data.get('recommendations', []))}",
                f"  Quality Score : {data.get('quality_score', 0):.1f}/100",
            ]
            for ins in data.get("insights", [])[:2]:
                lines.append(f"  → {ins.get('title', '')}")

        return "\n".join(lines)
