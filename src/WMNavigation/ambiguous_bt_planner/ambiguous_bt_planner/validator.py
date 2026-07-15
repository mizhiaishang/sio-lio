from __future__ import annotations

from dataclasses import dataclass, field
from typing import List
from xml.etree import ElementTree as ET

from ambiguous_bt_planner.primitives import PrimitiveCatalog


CONTROL_NODES = {"root", "BehaviorTree", "Sequence", "Fallback", "RetryUntilSuccessful"}


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self):
        return {"ok": self.ok, "errors": list(self.errors), "warnings": list(self.warnings)}


class BehaviorTreeValidator:
    """Static validator for BTGen-style BehaviorTree.CPP XML."""

    def __init__(self, catalog: PrimitiveCatalog = None) -> None:
        self.catalog = catalog or PrimitiveCatalog()

    def validate(self, xml_text: str) -> ValidationResult:
        errors: List[str] = []
        warnings: List[str] = []
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            return ValidationResult(False, ["XML parse error: %s" % exc], warnings)

        if root.tag != "root":
            errors.append("top-level tag must be <root>")
        if root.attrib.get("BTCPP_format") != "4":
            warnings.append("BTCPP_format should be 4")
        behavior_trees = list(root.findall("BehaviorTree"))
        if len(behavior_trees) != 1:
            errors.append("expected exactly one <BehaviorTree>, got %d" % len(behavior_trees))

        for node in root.iter():
            self._validate_node(node, errors, warnings)

        if not any(node.tag == "MoveTo" for node in root.iter()):
            warnings.append("tree has no MoveTo action")
        if not any(node.tag in {"ReportResult", "ReportFailure"} for node in root.iter()):
            warnings.append("tree has no report action")

        return ValidationResult(not errors, errors, warnings)

    def _validate_node(self, node, errors: List[str], warnings: List[str]) -> None:
        if node.tag in CONTROL_NODES:
            self._validate_control(node, errors)
            return
        if not self.catalog.has(node.tag):
            errors.append("unknown primitive <%s>" % node.tag)
            return
        primitive = self.catalog.get(node.tag)
        for attr in primitive.required_attrs:
            if attr not in node.attrib:
                errors.append("<%s> missing required attribute '%s'" % (node.tag, attr))
        for attr in node.attrib:
            if attr not in primitive.required_attrs and attr not in primitive.optional_attrs:
                warnings.append("<%s> has undeclared attribute '%s'" % (node.tag, attr))

    @staticmethod
    def _validate_control(node, errors: List[str]) -> None:
        if node.tag in {"Sequence", "Fallback"} and len(list(node)) == 0:
            errors.append("<%s> must have at least one child" % node.tag)
        if node.tag == "RetryUntilSuccessful":
            if "num_attempts" not in node.attrib:
                errors.append("<RetryUntilSuccessful> missing num_attempts")
            if len(list(node)) != 1:
                errors.append("<RetryUntilSuccessful> must have exactly one child")
