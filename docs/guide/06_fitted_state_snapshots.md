# Fitted-state snapshots

`LinearMixedModel` and `GeneralizedLinearMixedModel` expose two methods:

```rust,ignore
let json = fitted.snapshot_json()?;
// Persist `json`; the original model and its native handle may be dropped.
let mut restored = LinearMixedModel::restore_json(&json)?;
```

Use `GeneralizedLinearMixedModel::restore_json` for a GLMM. The returned model
supports the ordinary post-fit query APIs. Restoration reconstructs the design
and matrix factorizations at the recorded fitted parameters. It does not run
an optimizer or PIRLS, and does not replace the original fit's certificate.
Inference methods can still perform their documented fixed-parameter derivative
calculations. Explicit refitting, profiling, bootstrap and convergence
verification remain operations that intentionally optimize.

The snapshot preserves the original construction formula and compiler policy,
training columns, categorical level order and contrast coding, current response,
weights, covariance parameters, optimizer controls and evidence. GLMM snapshots
also retain the observed response, offsets, family/link, dispersion, fixed
coefficients, random modes, quadrature setting, effective estimator and the last
PIRLS working response and weights. Construction-time policy rebuilds the design;
the final recorded policy governs reconstruction of the fitted factors.
Optimizer controls include the TrustBQ start ladder, sample reuse, gradient
oracle, and active-face refit strategies retained by later refits. Missing or
unknown strategy values are refused rather than reset to constructor defaults.

RC8 introduces `mixeff-rs.portable-fitted-state` version `1.0.0`. Store the
entire JSON string unchanged and protect it like the original training data.
The schema name and version select the reader. Files from RC7 and earlier use
`mixeff-rs.fitted-state` version `1.0.0` and require their original build.

The portable format records the writer's crate version, source fingerprint,
Cargo features, target, profile, compiler and Rust flags for provenance.
Compatible readers can restore a fit when these differ. They verify the model
kind, reconstructed design and numerical results. Unknown formats, missing
settings and inconsistent results return an error without triggering a refit.
Post-fit queries use the reader's implementation.

A SHA-256 checksum covers the original serialized payload bytes and envelope
metadata. This detects accidental corruption; it does not authenticate the
producer or make deliberately rewritten snapshots trustworthy. Persist only
snapshots produced by the engine. Serialization refuses nonfinite fitted state,
controls and diagnostic values rather than allowing JSON to silently turn them
into missing values. Initial/trial optimizer objectives can legitimately be
infinite; those history fields use an explicit IEEE-754 bit encoding. Finite
floating-point values are round-tripped without decimal parsing loss.

Host progress and interrupt callbacks are process-local and are not serialized.
After restoration, a host can attach its callback without changing fitted state:

```rust,ignore
restored.set_progress_callback(Some(host_callback));
// Passing None clears the callback again.
```

Both model types expose this setter. Bootstrap execution with worker threads
continues to poll host callbacks only on the calling thread. Later calls to fit
with explicit options may replace the callback. For LMM bootstrap, use the
fallible `try_parametricbootstrap` or `parametricbootstrap_with_options` API;
the legacy infallible `parametricbootstrap` deliberately ignores callbacks.

Wrappers must store this payload separately and restore it when a live handle
is unavailable. Test saving, loading and querying in separate processes.
Each wrapper is responsible for compatibility of its own saved objects.
