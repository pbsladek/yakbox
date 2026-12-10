"""Match working artifacts to the plan and the master audio they consumed."""

from pathlib import Path

from yakbox._files import safe_child, sha256_file
from yakbox.audiobook.artifacts import (
    ArtifactKind,
    ArtifactRecord,
    load_artifact_record,
    verify_artifact,
)
from yakbox.audiobook.planner import BuildPlan, BuildStage, PlanNode
from yakbox.errors import ArtifactError

STAGE_KINDS = {
    BuildStage.SYNTHESIZE: ArtifactKind.RAW,
    BuildStage.MASTER: ArtifactKind.MASTER,
    BuildStage.ENCODE_MP3: ArtifactKind.DELIVERY,
    BuildStage.INSPECT: ArtifactKind.REPORT,
    BuildStage.VERIFY_MANUSCRIPT: ArtifactKind.REPORT,
}


class PlanArtifacts:
    """Share identity checks and verified chapter digests within one traversal."""

    def __init__(self, plan: BuildPlan, root: Path) -> None:
        self.root = root
        self.target = plan.target
        self._masters = {
            node.chapter_id: node.output
            for node in plan.nodes
            if node.stage is BuildStage.MASTER
        }
        self._digests: dict[str, str] = {}

    def master_digest(self, node: PlanNode) -> str | None:
        if node.stage in (BuildStage.SYNTHESIZE, BuildStage.MASTER):
            return None
        if node.chapter_id not in self._digests:
            path = safe_child(self.root, self._masters[node.chapter_id])
            self._digests[node.chapter_id] = sha256_file(path)
        return self._digests[node.chapter_id]

    def remember_verified(self, node: PlanNode, record: ArtifactRecord) -> None:
        if node.stage is BuildStage.MASTER:
            self._digests[node.chapter_id] = record.sha256

    def read(self, path: Path) -> ArtifactRecord:
        metadata = safe_child(
            self.root, path.with_suffix(f"{path.suffix}.artifact.json")
        )
        record = load_artifact_record(metadata, root=self.root)
        if record.path != path.resolve():
            raise ArtifactError("Artifact path differs from its sidecar")
        return record

    def matches(self, record: ArtifactRecord, node: PlanNode) -> bool:
        try:
            return (
                record.id == node.id
                and record.target == self.target
                and record.kind is STAGE_KINDS[node.stage]
                and record.dependencies == node.dependencies
                and record.fingerprint == node.fingerprint
                and record.path == node.output.resolve()
                and record.master_sha256 == self.master_digest(node)
            )
        except ArtifactError, OSError:
            return False

    def reusable(self, node: PlanNode) -> ArtifactRecord | None:
        try:
            record = self.read(node.output)
        except ArtifactError, OSError:
            return None
        if self.matches(record, node) and verify_artifact(record)[0]:
            self.remember_verified(node, record)
            return record
        return None

    def all_reusable(self, nodes: tuple[PlanNode, ...]) -> bool:
        return all(self.reusable(node) is not None for node in nodes)
