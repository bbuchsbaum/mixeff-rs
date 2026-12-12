//! Versioned, engine-owned fitted state. The wire version and model kind
//! select the reader. Writer identity is checksummed provenance. The model
//! must still reconstruct and verify its design and numerical witnesses
//! before any native query can use it.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

mod finite;

use crate::compiler::CompilerPolicy;
use crate::error::{MixedModelError, Result};
use crate::formula::Formula;
use crate::model::data::{CategoricalContrast, DataFrame};

include!(concat!(env!("OUT_DIR"), "/snapshot_engine.rs"));

pub(crate) const SNAPSHOT_SCHEMA_VERSION: &str = "1.0.0";
pub(crate) const SNAPSHOT_SCHEMA_NAME: &str = "mixeff-rs.portable-fitted-state";
const LEGACY_SCHEMA_NAME: &str = "mixeff-rs.fitted-state";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct TrainingRecipe {
    pub(crate) formula: Formula,
    pub(crate) frame: FrameSnapshot,
    pub(crate) compiler_policy: CompilerPolicy,
    pub(crate) weights: Option<Vec<f64>>,
}

impl TrainingRecipe {
    pub(crate) fn new(
        formula: Formula,
        frame: &DataFrame,
        compiler_policy: CompilerPolicy,
        weights: Option<Vec<f64>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            formula,
            frame: frame.snapshot_frame(),
            compiler_policy,
            weights,
        })
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let frame = DataFrame::from_snapshot_frame(&self.frame)?;
        if let Some(weights) = &self.weights {
            if weights.len() != frame.nrow() || weights.iter().any(|v| !v.is_finite() || *v < 0.0) {
                return Err(MixedModelError::InvalidArgument(
                    "snapshot weights have an invalid length or value".to_string(),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct FrameSnapshot {
    pub(crate) columns: Vec<SnapshotColumn>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum SnapshotColumn {
    Numeric {
        name: String,
        values: Vec<f64>,
    },
    Categorical {
        name: String,
        values: Vec<String>,
        levels: Vec<String>,
        refs: Vec<u32>,
        contrast: Option<CategoricalContrast>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SnapshotEnvelope {
    schema_name: String,
    schema_version: String,
    crate_version: String,
    engine_source_hash: String,
    features: String,
    target: String,
    profile: String,
    rustc: String,
    rustflags: String,
    model_kind: String,
    payload_json: String,
    sha256: String,
}

pub(crate) fn feature_identity() -> String {
    let mut enabled = Vec::new();
    for (name, on) in [
        ("nlopt", cfg!(feature = "nlopt")),
        ("prima", cfg!(feature = "prima")),
        ("parallel", cfg!(feature = "parallel")),
        ("scoped-parallel", cfg!(feature = "scoped-parallel")),
        ("unstable-internals", cfg!(feature = "unstable-internals")),
        ("rayon", cfg!(feature = "rayon")),
        ("faer-backend", cfg!(feature = "faer-backend")),
    ] {
        if on {
            enabled.push(name);
        }
    }
    enabled.join(",")
}

/// Stable on the wire even when implementation types move or are renamed.
pub(crate) trait SnapshotPayload {
    const KIND: &'static str;
}

pub(crate) fn encode_snapshot<T: Serialize + SnapshotPayload>(payload: &T) -> Result<String> {
    finite::validate(payload).map_err(|error| MixedModelError::Unsupported(error.to_string()))?;
    let mut envelope = SnapshotEnvelope {
        schema_name: SNAPSHOT_SCHEMA_NAME.to_string(),
        schema_version: SNAPSHOT_SCHEMA_VERSION.to_string(),
        crate_version: env!("CARGO_PKG_VERSION").to_string(),
        engine_source_hash: SNAPSHOT_ENGINE_SOURCE_HASH.to_string(),
        features: feature_identity(),
        target: SNAPSHOT_ENGINE_TARGET.to_string(),
        profile: SNAPSHOT_ENGINE_PROFILE.to_string(),
        rustc: SNAPSHOT_ENGINE_RUSTC.to_string(),
        rustflags: SNAPSHOT_ENGINE_RUSTFLAGS.to_string(),
        model_kind: T::KIND.to_string(),
        payload_json: serde_json::to_string(payload).map_err(json_error)?,
        sha256: String::new(),
    };
    envelope.sha256 = digest(&envelope)?;
    serde_json::to_string(&envelope).map_err(json_error)
}

pub(crate) fn decode_snapshot<T: serde::de::DeserializeOwned + SnapshotPayload>(
    json: &str,
) -> Result<T> {
    let envelope: SnapshotEnvelope = serde_json::from_str(json).map_err(json_error)?;
    if envelope.sha256 != digest(&envelope)? {
        return Err(MixedModelError::InvalidArgument(
            "snapshot integrity checksum mismatch".to_string(),
        ));
    }
    // Dispatch explicitly. Never infer compatibility from an engine version
    // or feed an unknown revision to a permissive serde reader.
    match (envelope.schema_name.as_str(), envelope.schema_version.as_str()) {
        (SNAPSHOT_SCHEMA_NAME, SNAPSHOT_SCHEMA_VERSION) => {
            if envelope.model_kind != T::KIND {
                return Err(MixedModelError::InvalidArgument(format!(
                    "expected {} snapshot, got {}", T::KIND, envelope.model_kind
                )));
            }
            serde_json::from_str(&envelope.payload_json).map_err(json_error)
        }
        (LEGACY_SCHEMA_NAME, "1.0.0") => Err(MixedModelError::Unsupported(format!(
            "legacy build-specific snapshot from mixeff-rs {} requires its original build. Stored results remain readable. Refit explicitly to create a new fit",
            envelope.crate_version
        ))),
        (name, version) => Err(MixedModelError::Unsupported(format!(
            "unsupported fitted-state schema {name} {version} from mixeff-rs {}. This reader supports {SNAPSHOT_SCHEMA_NAME} {SNAPSHOT_SCHEMA_VERSION}",
            envelope.crate_version
        ))),
    }
}

fn json_error(error: serde_json::Error) -> MixedModelError {
    MixedModelError::InvalidArgument(format!("invalid fitted-state snapshot JSON: {error}"))
}

fn digest(envelope: &SnapshotEnvelope) -> Result<String> {
    // A JSON tuple supplies unambiguous framing. Hash the original payload
    // bytes, not a deserialized/normalized representation that may drop fields.
    let bytes = serde_json::to_vec(&(
        &envelope.schema_name,
        &envelope.schema_version,
        &envelope.crate_version,
        &envelope.engine_source_hash,
        &envelope.features,
        &envelope.target,
        &envelope.profile,
        &envelope.rustc,
        &envelope.rustflags,
        &envelope.model_kind,
        &envelope.payload_json,
    ))
    .map_err(json_error)?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

#[cfg(test)]
mod tests {
    use super::*;

    impl SnapshotPayload for crate::compiler::OptimizerCertificate {
        const KIND: &'static str = "test-certificate";
    }
    impl SnapshotPayload for Vec<f64> {
        const KIND: &'static str = "test-numbers";
    }
    impl SnapshotPayload for Vec<String> {
        const KIND: &'static str = "test-strings";
    }

    #[test]
    fn snapshot_integrity_covers_exact_payload_bytes_and_model_kind() {
        let json = encode_snapshot(&vec![0.12345678901234568_f64]).unwrap();
        assert_eq!(
            decode_snapshot::<Vec<f64>>(&json).unwrap(),
            vec![0.12345678901234568]
        );
        let mut envelope: SnapshotEnvelope = serde_json::from_str(&json).unwrap();
        envelope.payload_json = "[0.2]".into();
        assert!(decode_snapshot::<Vec<f64>>(&serde_json::to_string(&envelope).unwrap()).is_err());
        assert!(decode_snapshot::<Vec<String>>(&json).is_err());
        assert!(encode_snapshot(&vec![f64::NAN]).is_err());
    }

    #[test]
    fn writer_identity_is_provenance_but_format_and_kind_are_mandatory() {
        let json = encode_snapshot(&vec![1.0]).unwrap();
        let mut e: SnapshotEnvelope = serde_json::from_str(&json).unwrap();
        let flags: Vec<_> = e.features.split(',').collect();
        assert_eq!(flags.contains(&"parallel"), cfg!(feature = "parallel"));
        assert_eq!(
            flags.contains(&"scoped-parallel"),
            cfg!(feature = "scoped-parallel")
        );
        let read = |e: &mut SnapshotEnvelope| {
            e.sha256 = digest(e).unwrap();
            decode_snapshot::<Vec<f64>>(&serde_json::to_string(e).unwrap())
        };
        e.crate_version = "1.0.0".into();
        e.engine_source_hash = "other".into();
        e.features = "other".into();
        e.target = "other".into();
        e.profile = "other".into();
        e.rustc = "other".into();
        e.rustflags = "other".into();
        assert_eq!(read(&mut e).unwrap(), vec![1.0]);
        e.model_kind = "wrong".into();
        assert!(read(&mut e).is_err());
        e.model_kind = "test-numbers".into();
        assert_eq!(e.schema_name, "mixeff-rs.portable-fitted-state");
        assert_eq!(e.schema_version, "1.0.0");
        e.schema_name = "mixeff-rs.fitted-state".into();
        assert!(read(&mut e)
            .unwrap_err()
            .to_string()
            .contains("original build"));
        e.schema_name = "unknown".into();
        assert!(matches!(read(&mut e), Err(MixedModelError::Unsupported(_))));
        e.schema_name = SNAPSHOT_SCHEMA_NAME.into();
        for version in ["1.0.1", "1.1.0", "2.0.0"] {
            e.schema_version = version.into();
            assert!(matches!(read(&mut e), Err(MixedModelError::Unsupported(_))));
        }
    }

    #[test]
    fn snapshot_refuses_missing_and_incompatible_envelopes() {
        let json = encode_snapshot(&vec![1.0_f64]).unwrap();
        for key in [
            "schema_version",
            "crate_version",
            "engine_source_hash",
            "features",
        ] {
            let mut value: serde_json::Value = serde_json::from_str(&json).unwrap();
            value[key] = "incompatible".into();
            assert!(
                decode_snapshot::<Vec<f64>>(&value.to_string()).is_err(),
                "{key}"
            );
        }
        let mut value: serde_json::Value = serde_json::from_str(&json).unwrap();
        value.as_object_mut().unwrap().remove("payload_json");
        assert!(decode_snapshot::<Vec<f64>>(&value.to_string()).is_err());
    }
}

// Tests instrument the actual optimizer dispatches, rather than inferring
// non-search from an unchanged `feval` field.  Production calls compile away.
#[cfg(test)]
thread_local! { static OPTIMIZER_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

#[cfg(test)]
pub(crate) fn record_optimizer_entry() {
    OPTIMIZER_ENTRIES.with(|count| count.set(count.get() + 1));
}
#[cfg(not(test))]
pub(crate) fn record_optimizer_entry() {}

#[cfg(test)]
pub(crate) struct OptimizerEntryGuard(usize);
#[cfg(test)]
impl OptimizerEntryGuard {
    pub(crate) fn expect_none() -> Self {
        Self(OPTIMIZER_ENTRIES.with(|count| count.get()))
    }
    pub(crate) fn entries_since(&self) -> usize {
        OPTIMIZER_ENTRIES.with(|count| count.get() - self.0)
    }
}
