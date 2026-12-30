from importlib.metadata import metadata

from prs_ui.components.prs_section import (
    prs_ancestry_selector,
    prs_build_selector,
    prs_compute_button,
    prs_engine_selector,
    prs_progress_section,
    prs_percentile_basis_selector,
    prs_restoration_selector,
    prs_results_chart_panel,
    prs_results_clickable_table,
    prs_results_table,
    prs_results_with_chart,
    prs_scores_selector,
    prs_section,
    prs_shared_build_bar,
    prs_workbench,
    trait_results_chart_panel,
    trait_results_clickable_table,
    trait_results_with_chart,
    trait_summary_table,
)
from prs_ui.components.vcf_source import vcf_source_section
from prs_ui.components.vega_chart import VegaLiteChart, vega_chart
from prs_ui.mixin import PRSComputeStateMixin, build_results_grid, build_trait_summary_rows

_meta = metadata("prs-ui")
__version__: str = _meta["Version"]
__package_name__: str = _meta["Name"]

__all__ = [
    "PRSComputeStateMixin",
    "VegaLiteChart",
    "build_results_grid",
    "build_trait_summary_rows",
    "prs_ancestry_selector",
    "prs_build_selector",
    "prs_compute_button",
    "prs_engine_selector",
    "prs_progress_section",
    "prs_percentile_basis_selector",
    "prs_restoration_selector",
    "prs_results_chart_panel",
    "prs_results_clickable_table",
    "prs_results_table",
    "prs_results_with_chart",
    "prs_scores_selector",
    "prs_section",
    "prs_shared_build_bar",
    "prs_workbench",
    "trait_results_chart_panel",
    "trait_results_clickable_table",
    "trait_results_with_chart",
    "trait_summary_table",
    "vcf_source_section",
    "vega_chart",
    "__version__",
    "__package_name__",
]
