from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Optional, Sequence

PROJECT_ROOT = Path(os.environ.get("WORKTREE_ROOT", str(Path(__file__).resolve().parents[4])))
DEPS_ROOT = PROJECT_ROOT / "deps"
DEFAULT_CONCEPTGRAPH_ROOT = DEPS_ROOT / "conceptgraph"
DEFAULT_MAMBA_ROOT_PREFIX = DEPS_ROOT / "micromamba-root"


class ConceptGraphCommandBuilder:
    """Builds reproducible ConceptGraph shell commands for an exported dataset."""

    def __init__(
        self,
        conceptgraph_root: Path = DEFAULT_CONCEPTGRAPH_ROOT,
        env_files: Optional[Sequence[Path]] = None,
        conceptgraph_env: str = "conceptgraph",
        mamba_root_prefix: Path = DEFAULT_MAMBA_ROOT_PREFIX,
    ) -> None:
        self.conceptgraph_root = Path(conceptgraph_root)
        self.env_files = list(env_files) if env_files is not None else [
            self.conceptgraph_root / "env_vars.bash",
            self.conceptgraph_root / "env_vars.semantic_lio.bash",
        ]
        self.conceptgraph_env = conceptgraph_env
        self.mamba_root_prefix = Path(mamba_root_prefix)
        self.micromamba_bin = self.mamba_root_prefix.parent / "micromamba-bin" / "micromamba"

    def detection_command(
        self,
        dataset_root: Path,
        dataset_config: Path,
        scene_id: str,
        stride: int = 1,
        class_set: str = "none",
        python_command: str = "python",
        include_cd: bool = True,
    ) -> str:
        parts = []
        if include_cd:
            parts.extend(["cd", str(self.conceptgraph_root), "&&"])
        parts.extend(
            [
                python_command,
                "conceptgraph/scripts/generate_gsa_results.py",
                "--dataset_root",
                str(dataset_root),
                "--dataset_config",
                str(dataset_config),
                "--scene_id",
                scene_id,
                "--class_set",
                class_set,
                "--stride",
                str(stride),
            ]
        )
        return _join(parts)

    def mapping_command(
        self,
        dataset_root: Path,
        dataset_config: Path,
        scene_id: str,
        stride: int = 1,
        gsa_variant: str = "none",
        save_suffix: str = "semantic_lio",
        mask_conf_threshold: float = 0.20,
        python_command: str = "python",
        include_cd: bool = True,
    ) -> str:
        parts = []
        if include_cd:
            parts.extend(["cd", str(self.conceptgraph_root), "&&"])
        parts.extend(
            [
                python_command,
                "conceptgraph/slam/cfslam_pipeline_batch.py",
                "dataset_root=%s" % dataset_root,
                "dataset_config=%s" % dataset_config,
                "scene_id=%s" % scene_id,
                "stride=%d" % stride,
                "spatial_sim_type=overlap",
                "mask_conf_threshold=%.3f" % float(mask_conf_threshold),
                "match_method=sim_sum",
                "sim_threshold=1.2",
                "dbscan_eps=0.1",
                "gsa_variant=%s" % gsa_variant,
                "class_agnostic=True" if gsa_variant == "none" else "class_agnostic=False",
                "skip_bg=True",
                "max_bbox_area_ratio=0.5",
                "save_suffix=%s" % save_suffix,
            ]
        )
        return _join(parts)

    def script(
        self,
        dataset_root: Path,
        dataset_config: Path,
        scene_id: str,
        stride: int = 1,
        class_set: str = "none",
        save_suffix: str = "semantic_lio",
        mask_conf_threshold: float = 0.20,
        skip_detection: bool = False,
    ) -> str:
        gsa_variant = class_set
        lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "",
            "export MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX:-%s}" % shlex.quote(
                str(self.mamba_root_prefix)
            ),
        ]
        for env_file in self.env_files:
            lines.append("if [ -f %s ]; then source %s; fi" % (_q(env_file), _q(env_file)))
        lines.extend(
            [
                *_conceptgraph_runtime_env_lines(),
                "if [ -n \"${GSA_PATH:-}\" ]; then",
                "  export PYTHONPATH=\"${GSA_PATH}:${GSA_PATH}/Tag2Text:${GSA_PATH}/GroundingDINO:${PYTHONPATH:-}\"",
                "fi",
                "",
                "run_conceptgraph_python() {",
                "  if [ -x %s ]; then" % _q(self.micromamba_bin),
                "    %s run -n ${CONCEPTGRAPH_ENV:-%s} python \"$@\""
                % (_q(self.micromamba_bin), shlex.quote(self.conceptgraph_env)),
                "  elif command -v micromamba >/dev/null 2>&1; then",
                "    micromamba run -n ${CONCEPTGRAPH_ENV:-%s} python \"$@\"" % shlex.quote(
                    self.conceptgraph_env
                ),
                "  elif [ -x /usr/local/bin/micromamba ]; then",
                "    /usr/local/bin/micromamba run -n ${CONCEPTGRAPH_ENV:-%s} python \"$@\""
                % shlex.quote(self.conceptgraph_env),
                "  else",
                "    python \"$@\"",
                "  fi",
                "}",
                "",
                "cd %s" % _q(self.conceptgraph_root),
                "",
            ]
        )
        if not skip_detection:
            lines.extend(
                [
                    self.detection_command(
                        dataset_root,
                        dataset_config,
                        scene_id,
                        stride,
                        class_set,
                        python_command="run_conceptgraph_python",
                        include_cd=False,
                    ),
                    "",
                ]
            )
        else:
            lines.extend(
                [
                    "echo 'Using precomputed Grounded-SAM/CLIP detections from resident GPU service'",
                    "",
                ]
            )
        lines.extend(
            [
                self.mapping_command(
                    dataset_root,
                    dataset_config,
                    scene_id,
                    stride,
                    gsa_variant=gsa_variant,
                    save_suffix=save_suffix,
                    mask_conf_threshold=mask_conf_threshold,
                    python_command="run_conceptgraph_python",
                    include_cd=False,
                ),
                "",
            ]
        )
        return "\n".join(lines)

    def scenegraph_script(
        self,
        mapfile: Path,
        cache_dir: Path,
        min_views_per_object: int = 1,
        masking_option: str = "red_outline",
    ) -> str:
        lines = self._script_prelude()
        scenegraph_script = "conceptgraph/scenegraph/build_scenegraph_cfslam.py"
        cache_dir = Path(cache_dir)
        lines.extend(
            [
                "mkdir -p %s" % _q(cache_dir),
                "",
                "run_conceptgraph_python %s \\" % _q(scenegraph_script),
                "  --mode extract-node-captions \\",
                "  --cachedir %s \\" % _q(cache_dir),
                "  --mapfile %s \\" % _q(mapfile),
                "  --min-views-per-object %d \\" % int(min_views_per_object),
                "  --masking-option %s" % _q(masking_option),
                "",
                "run_conceptgraph_python %s \\" % _q(scenegraph_script),
                "  --mode refine-node-captions \\",
                "  --cachedir %s \\" % _q(cache_dir),
                "  --mapfile %s \\" % _q(mapfile),
                "  --min-views-per-object %d \\" % int(min_views_per_object),
                "  --masking-option %s" % _q(masking_option),
                "",
                "run_conceptgraph_python %s \\" % _q(scenegraph_script),
                "  --mode build-scenegraph \\",
                "  --cachedir %s \\" % _q(cache_dir),
                "  --mapfile %s \\" % _q(mapfile),
                "  --min-views-per-object %d \\" % int(min_views_per_object),
                "  --masking-option %s" % _q(masking_option),
                "",
                "run_conceptgraph_python %s \\" % _q(scenegraph_script),
                "  --mode generate-scenegraph-json \\",
                "  --cachedir %s \\" % _q(cache_dir),
                "  --mapfile %s \\" % _q(mapfile),
                "  --min-views-per-object %d \\" % int(min_views_per_object),
                "  --masking-option %s" % _q(masking_option),
                "",
            ]
        )
        return "\n".join(lines)

    def _script_prelude(self) -> List[str]:
        lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "",
            "export MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX:-%s}" % shlex.quote(
                str(self.mamba_root_prefix)
            ),
        ]
        for env_file in self.env_files:
            lines.append("if [ -f %s ]; then source %s; fi" % (_q(env_file), _q(env_file)))
        lines.extend(
            [
                *_conceptgraph_runtime_env_lines(),
                "if [ -n \"${GSA_PATH:-}\" ]; then",
                "  export PYTHONPATH=\"${GSA_PATH}:${GSA_PATH}/Tag2Text:${GSA_PATH}/GroundingDINO:${PYTHONPATH:-}\"",
                "fi",
                "if [ -n \"${LLAVA_PYTHON_PATH:-}\" ]; then",
                "  export PYTHONPATH=\"${LLAVA_PYTHON_PATH}:${PYTHONPATH:-}\"",
                "fi",
                "",
                "run_conceptgraph_python() {",
                "  if [ -x %s ]; then" % _q(self.micromamba_bin),
                "    %s run -n ${CONCEPTGRAPH_ENV:-%s} python \"$@\""
                % (_q(self.micromamba_bin), shlex.quote(self.conceptgraph_env)),
                "  elif command -v micromamba >/dev/null 2>&1; then",
                "    micromamba run -n ${CONCEPTGRAPH_ENV:-%s} python \"$@\"" % shlex.quote(
                    self.conceptgraph_env
                ),
                "  elif [ -x /usr/local/bin/micromamba ]; then",
                "    /usr/local/bin/micromamba run -n ${CONCEPTGRAPH_ENV:-%s} python \"$@\""
                % shlex.quote(self.conceptgraph_env),
                "  else",
                "    python \"$@\"",
                "  fi",
                "}",
                "",
                "cd %s" % _q(self.conceptgraph_root),
                "",
            ]
        )
        return lines


def _q(value: object) -> str:
    return shlex.quote(str(value))


def _conceptgraph_runtime_env_lines() -> List[str]:
    hf_home = PROJECT_ROOT / "runtime" / "cache" / "huggingface"
    return [
        "case \"${HF_ENDPOINT:-}\" in",
        "  \"\"|*\"{\"*|*\"}\"*) export HF_ENDPOINT=https://hf-mirror.com ;;",
        "esac",
        "export HUGGINGFACE_CO_URL_TEMPLATE=\"$(${PYTHON:-python3} - <<'PY'",
        "import os",
        "endpoint = os.environ.get('HF_ENDPOINT', 'https://hf-mirror.com').rstrip('/')",
        "print(endpoint + '/{repo_id}/resolve/{revision}/{filename}')",
        "PY",
        ")\"",
        "export HF_HOME=${HF_HOME:-%s}" % shlex.quote(str(hf_home)),
        "export HUGGINGFACE_HUB_CACHE=${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}",
        "export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}",
        "export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}",
    ]


def _join(parts: Iterable[object]) -> str:
    return " ".join(_q(part) for part in parts)
