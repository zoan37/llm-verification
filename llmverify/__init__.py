"""llmverify: statistical, cryptographic, and hardware-TEE verification of LLM endpoints."""

from __future__ import annotations

__version__ = "0.3.0"

from .consensus import (
    ConsensusReport,
    EndpointConsensus,
    SharedBackendPair,
    analyze_provider_consensus,
    diff_eval_reports,
    load_raw_dir,
)
from .exchange_forensics import (
    PennyJumperMatch,
    PrefixInjectionFinding,
    PriceJitterReport,
    ResidencyAuditRow,
    SettlementAuditResult,
    audit_clearinghouse_settlement,
    audit_parameter_compliance,
    detect_fake_residency_kv,
    detect_penny_jumper,
    detect_prefix_injection_cliff,
    detect_price_jitter_bot,
)
from .forensics import (
    FaultAttributionResult,
    check_engine_privacy_config,
    classify_fault_signature,
)
try:
    from .gauntlet import GauntletReport, run_gauntlet
except ImportError:  # optional cryptography dep
    GauntletReport = None  # type: ignore[assignment,misc]
    run_gauntlet = None  # type: ignore[assignment]
from .measure import (
    EnclaveManifest,
    SnpPage,
    TdxSection,
    compute_file_merkle_root,
    compute_nitro_eif_pcrs,
    compute_nitro_pcr,
    compute_snp_image_launch_digest,
    compute_snp_launch_digest,
    compute_tdx_mrtd,
    replay_rtmr,
    verify_manifest_consistency,
)
from .vision_canary import (
    VisionCanaryReport,
    analyze_vision_receipts,
    detect_vision_anomalies,
    probe_vision_endpoint,
    render_synthetic_chart_png,
)
from .live_html import render_live_hub_html, render_suite_html
from .suite import (
    PROBE_CATALOG,
    ProbeOutcome,
    ProbeSpec,
    analyze_saved_suite,
    build_hub_index,
    build_suite_report,
    list_catalog,
    run_live_suite,
    update_timeseries,
)
from .neural import (
    ActionRiskTxNumpy,
    Axial2DScaleTxNumpy,
    BlindSpliceRouterTxNumpy,
    EnvelopeConformalCalibrator,
    FiveWayVovkWangVerifier,
    FourWayVovkWangVerifier,
    NeuralSpanVerdict,
    RankDisplacementCalibrator,
    SixWayVovkWangVerifier,
    SpanCoherentDiffCalibrator,
    TailJaccardCalibrator,
    ThreeWayVovkWangVerifier,
    UniversalScaleTxNumpy,
    build_axial2d_features,
    extract_blind_span_features,
    extract_span_raw120,
    rank_displacement_rms,
    span_coherent_diff,
    tail_jaccard_deficit,
)
from .xray import XrayReport, xray_attestation, xray_url

__all__ = [
    "__version__",
    "ConsensusReport",
    "EnclaveManifest",
    "EndpointConsensus",
    "EnvelopeConformalCalibrator",
    "GauntletReport",
    "NeuralSpanVerdict",
    "PennyJumperMatch",
    "PrefixInjectionFinding",
    "PriceJitterReport",
    "ResidencyAuditRow",
    "SettlementAuditResult",
    "SharedBackendPair",
    "SnpPage",
    "TdxSection",
    "Axial2DScaleTxNumpy",
    "SixWayVovkWangVerifier",
    "ThreeWayVovkWangVerifier",
    "UniversalScaleTxNumpy",
    "VisionCanaryReport",
    "XrayReport",
    "extract_span_raw120",
    "analyze_provider_consensus",
    "analyze_vision_receipts",
    "audit_clearinghouse_settlement",
    "audit_parameter_compliance",
    "check_engine_privacy_config",
    "detect_fake_residency_kv",
    "detect_penny_jumper",
    "detect_prefix_injection_cliff",
    "detect_price_jitter_bot",
    "compute_file_merkle_root",
    "compute_nitro_eif_pcrs",
    "compute_nitro_pcr",
    "compute_snp_image_launch_digest",
    "compute_snp_launch_digest",
    "compute_tdx_mrtd",
    "detect_vision_anomalies",
    "diff_eval_reports",
    "load_raw_dir",
    "probe_vision_endpoint",
    "render_synthetic_chart_png",
    "replay_rtmr",
    "run_gauntlet",
    "verify_manifest_consistency",
    "xray_attestation",
    "xray_url",
]
