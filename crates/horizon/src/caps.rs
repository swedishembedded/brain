// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The timeline model behind the generalized [`capability`] interface: what
//! makes `brain horizon predict` and `brain do brain/horizon predict` work,
//! and (through the catalog's resident adapter) the same action on every
//! served surface.
//!
//! One action, `predict`. Its input is ONE of two blobs:
//!
//! - `subjects`: subjects in `timeline-v1` (one JSON object per line); for
//!   each, at every requested time, the probability of surviving every
//!   absorbing outcome and each outcome code's cumulative incidence come out
//!   as JSON lines;
//! - `history`: patient histories in the update format
//!   ([`crate::history`]: one object, an array or one per line); for each, a
//!   [`RiskForecast`](crate::forecast::RiskForecast) (identity, coverage,
//!   curves, risks at the requested times as horizons, support, warnings),
//!   one JSON line per history in the `predictions` blob and the same list
//!   as the `forecasts` output. A forecast does not diagnose or recommend
//!   treatment.
//!
//! A time past the model's last knot is refused, not extrapolated: the model
//! says nothing there. Both kinds of request share one forward pass.
//!
//! Every answer carries `support`: whether the subject is inside what the model
//! was trained on (`supported`: true, false, or null when the model records no
//! support), a continuous `ood_score` (1 at the edge of the support) and typed
//! `warnings`. A subject whose score is above the `max_ood_score` threshold
//! (default 1: any warning) gets `{"risk": "unavailable", "reason":
//! "insufficient support"}` INSTEAD of probabilities. Unknown variables,
//! categories and event codes score 10, so they are refused unless an
//! operator raises the threshold past it on purpose.
//!
//! A model saved with a calibration also answers `cif_calibrated` (the
//! calibrated risk) and `cif_interval` (its Venn-Abers interval; `null`
//! throughout for the logistic calibration, which has none) beside the raw
//! `cif`, per code and time; `null` at a time that was not calibrated.
//!
//! The model directory is the one `TimelineModel::save` (SDK) writes. On a
//! served surface it is the model store's: a saved model installed as `local/<name>` is its own served model (see the
//! catalog's `resident_horizon`), never a caller's parameter.
//! caller's parameter.

use std::path::Path;
use std::sync::Arc;

use capability::{
    Action, ActionResult, ActionSpec, Blob, BlobSpec, Invocation, Manifest, Media, Outcome,
    ParamSpec, ParamType, Progress, Provider,
};
use serde_json::{json, Value};

use crate::calibration::Calibrated;
use crate::config::TIME_AGO_SPAN;
use crate::ensemble::{Loaded, Members};
use crate::forecast::{ForecastRequest, RiskForecast};
use crate::history::PatientHistory;
use crate::lifecycle::{self, calibrate_spec, eval_spec, train_spec};
use crate::saved::{parse_jsonl, Saved, Scored};
use crate::support::AssessOptions;
use crate::timeline::Subject;

/// The model id on the CLI and every served surface.
pub const MODEL: &str = "brain/horizon";
/// The `max_ood_score` threshold when the caller names none.
pub use crate::support::DEFAULT_MAX_OOD_SCORE;
/// Times reported when the caller names none (in the dataset's unit).
pub const DEFAULT_TIMES: &str = "5,10";
/// The quantile levels of a value forecast when the caller names none.
pub const DEFAULT_LEVELS: &str = "0.05,0.5,0.95";

/// The `predict` action's schema.
pub fn predict_spec() -> ActionSpec {
    ActionSpec::new(
        "predict",
        "outcome probabilities over time for each subject of a timeline-v1 file, or a structured risk forecast for each patient history",
    ).cancellable()
    .param(
        ParamSpec::new(
            "weights",
            ParamType::Str,
            "directory of a saved timeline model (model.safetensors + vocab.json, and calibration.json when calibrated) or of an ensemble (ensemble.json + members/)",
        )
        .required()
        .host_resolved(),
    )
    .param(
        ParamSpec::new(
            "times",
            ParamType::Str,
            "comma-separated times after entry (after as_of, for a history: its forecast horizons, each above 0), in the data's unit",
        )
        .default(json!(DEFAULT_TIMES)),
    )
    .param(
        ParamSpec::new(
            "max_ood_score",
            ParamType::Float,
            "subjects whose out-of-distribution score is above this get `risk: unavailable` instead of probabilities (1 = the edge of the training support; unknown variables, categories and event codes score 10)",
        )
        .default(json!(DEFAULT_MAX_OOD_SCORE)),
    )
    .param(ParamSpec::new("next_events", ParamType::Bool, "also answer, for subjects, which code of the model's next-event group happens first by each time (`next_event`; a model trained with next_events)").default(json!(false)))
    .param(ParamSpec::new("forecast", ParamType::Str, "comma-separated numeric variables to also forecast for subjects, as quantiles `forecast_ahead` after entry (`forecast`; a model trained with forecasts, not an ensemble)"))
    .param(ParamSpec::new("forecast_ahead", ParamType::Float, "how long after entry the `forecast` variables are forecast, in the data's unit, up to the span of the model's time axis (a longer one is the same query)").min(0.0).max(TIME_AGO_SPAN))
    .param(ParamSpec::new("forecast_levels", ParamType::Str, "comma-separated quantile levels of each forecast, each in (0, 1)").default(json!(DEFAULT_LEVELS)))
    .input(BlobSpec::new(
        "subjects",
        Media::Text,
        "timeline-v1: one subject per line (give this or history)",
    ))
    .input(BlobSpec::new(
        "history",
        Media::Text,
        "patient histories: JSON {as_of, birth?, static?, events: [{time, code, value?, unit?}]}, one object, an array or one per line (give this or subjects)",
    ))
    .output(BlobSpec::new(
        "predictions",
        Media::Text,
        "JSON lines. For subjects: {subject_id, times, survival, cif: {code: [...]}, support: {supported, ood_score, warnings}} (+ cif_calibrated, cif_interval of a calibrated model); an unsupported subject: {subject_id, risk: \"unavailable\", reason, support}. For a history: a risk forecast {subject_id, as_of, model, coverage, risk, curves, horizons, support, input_warnings, disclaimer}",
    ))
}

/// The full, static manifest: safe to build with no model loaded.
pub fn manifest() -> Manifest {
    Manifest::new(
        MODEL,
        "continuous-time timeline model: competing-outcome probabilities at any time from irregular records",
        vec![predict_spec(), train_spec(), eval_spec(), calibrate_spec()],
    )
}

/// The manifest a served model advertises under its own id `model` (a saved model in the model store): the model
/// directory is the host's, so it is not a parameter there, and training is not an action of a loaded model (it is
/// the training service's `timeline_train`).
pub fn manifest_resident(model: &str) -> Manifest {
    let mut manifest = manifest().for_serving();
    manifest.model = model.to_string();
    manifest.actions.retain(|a| a.name != "train");
    manifest
}

/// The requested times, each finite, non-negative and within the model.
fn times(inv: &Invocation, horizon: f64) -> Result<Vec<f64>, String> {
    let text = inv
        .get_str("times")
        .unwrap_or_else(|| DEFAULT_TIMES.to_string());
    let parsed: Vec<f64> = text
        .split(',')
        .map(|t| {
            t.trim()
                .parse::<f64>()
                .map_err(|e| format!("horizon: time '{t}': {e}"))
        })
        .collect::<Result<_, _>>()?;
    if parsed.is_empty() {
        return Err("horizon: no times requested".into());
    }
    if let Some(t) = parsed
        .iter()
        .find(|t| !(t.is_finite() && **t >= 0.0 && **t <= horizon))
    {
        return Err(format!(
            "horizon: time {t} is outside the model's range [0, {horizon}]"
        ));
    }
    Ok(parsed)
}

/// One request, parsed and validated: its subjects, the times asked for and
/// the support threshold above which a subject gets no probability. A request
/// made of patient histories keeps them beside the subjects they became.
struct Request {
    subjects: Vec<Subject>,
    histories: Option<Vec<PatientHistory>>,
    times: Vec<f64>,
    max_ood_score: f64,
    next_events: bool,
    forecast: Option<ValueForecast>,
}

/// The value forecasts a request asks for: these variables, this long after
/// entry, at these quantile levels.
struct ValueForecast {
    variables: Vec<String>,
    ahead: f64,
    levels: Vec<f64>,
}

/// What `next_events` and `forecast` ask of `saved`, refused by name where the model cannot answer it.
fn extras(saved: &Saved, inv: &Invocation, histories: bool) -> Result<(bool, Option<ValueForecast>), String> {
    let next_events = inv.get_bool("next_events").unwrap_or(false);
    let variables: Vec<String> = inv.get_str("forecast").unwrap_or_default().split(',').map(str::trim).filter(|v| !v.is_empty()).map(str::to_owned).collect();
    if histories && (next_events || !variables.is_empty()) {
        return Err("horizon: next_events and forecast answer for subjects, not for histories".into());
    }
    if next_events && saved.vocab.next_events.is_empty() {
        return Err("horizon: next_events: this model was trained without a next-event group (train it with next_events)".into());
    }
    if variables.is_empty() {
        return Ok((next_events, None));
    }
    if saved.model.cfg.forecasts == 0 {
        return Err("horizon: forecast: this model has no forecast head (train it with forecasts)".into());
    }
    let ahead = inv.get_f64("forecast_ahead").ok_or("horizon: forecast needs forecast_ahead, how long after entry")?;
    let levels = inv
        .get_str("forecast_levels")
        .unwrap_or_else(|| DEFAULT_LEVELS.to_string())
        .split(',')
        .map(|l| l.trim().parse::<f64>().map_err(|e| format!("horizon: forecast level '{l}': {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((next_events, Some(ValueForecast { variables, ahead, levels })))
}

/// The text of the input blob `name`, if it was given.
fn blob_text<'a>(inv: &'a Invocation, name: &str) -> Result<Option<&'a str>, String> {
    inv.get_blob(name)
        .map(|b| std::str::from_utf8(&b.bytes).map_err(|e| format!("horizon: {name} is not UTF-8: {e}")))
        .transpose()
}

fn parse_request(saved: &Saved, inv: &Invocation) -> Result<Request, String> {
    let (subjects, histories) = match (blob_text(inv, "subjects")?, blob_text(inv, "history")?) {
        (Some(_), Some(_)) => {
            return Err("horizon: give either the 'subjects' or the 'history' input, not both".into())
        }
        (Some(text), None) => {
            let subjects = parse_jsonl(text).map_err(|e| format!("horizon: subjects {e}"))?;
            // A unit mismatch fails THIS request, not the batch it is scored in.
            for s in &subjects {
                saved.vocab.check_units(s).map_err(|e| format!("horizon: {e}"))?;
            }
            (subjects, None)
        }
        (None, Some(text)) => {
            let histories = PatientHistory::parse_all(text).map_err(|e| format!("horizon: {e}"))?;
            let subjects = histories
                .iter()
                .map(|h| h.to_subject(&saved.vocab).map_err(|e| format!("horizon: {e}")))
                .collect::<Result<Vec<_>, _>>()?;
            (subjects, Some(histories))
        }
        (None, None) => {
            return Err("horizon: the 'subjects' or the 'history' input blob is required".into())
        }
    };
    let times = times(inv, saved.horizon())?;
    let max_ood_score = match inv.get_f64("max_ood_score") {
        None => DEFAULT_MAX_OOD_SCORE,
        Some(m) if m > 0.0 => m,
        Some(m) => return Err(format!("horizon: max_ood_score must be positive, got {m}")),
    };
    if histories.is_some() {
        ForecastRequest::new(times.iter().copied())
            .max_ood_score(max_ood_score)
            .validate(saved.horizon())
            .map_err(|e| format!("horizon: {e}"))?;
    }
    let (next_events, forecast) = extras(saved, inv, histories.is_some())?;
    Ok(Request { subjects, histories, times, max_ood_score, next_events, forecast })
}

/// One subject as every member of the model scored it: `(model, its scores)`.
type Views<'a> = Vec<(&'a Saved, &'a Scored)>;

/// One request of patient histories: a forecast per history (an ensemble's
/// members combined into their mean and range), as JSON lines and as the
/// `forecasts` output.
fn render_forecasts(histories: &[PatientHistory], req: &Request, members: &[(&Saved, &[Scored])]) -> ActionResult {
    let forecast_request = ForecastRequest::new(req.times.iter().copied()).max_ood_score(req.max_ood_score);
    let identities: Vec<_> = members
        .iter()
        .map(|(saved, _)| saved.identity().map_err(|e| format!("horizon: {e}")))
        .collect::<Result<_, _>>()?;
    let forecasts: Vec<RiskForecast> = histories
        .iter()
        .enumerate()
        .map(|(i, h)| {
            let parts: Vec<RiskForecast> = members
                .iter()
                .zip(&identities)
                .map(|((saved, scored), identity)| RiskForecast::from_scored(saved, identity, h, &scored[i], &forecast_request))
                .collect();
            match parts.len() {
                1 => Ok(parts.into_iter().next().expect("one part")),
                _ => RiskForecast::ensemble(&parts).map_err(|e| format!("horizon: {e}")),
            }
        })
        .collect::<Result<_, _>>()?;
    let mut out = String::new();
    for f in &forecasts {
        out.push_str(&serde_json::to_string(f).map_err(|e| format!("horizon: {e}"))?);
        out.push('\n');
    }
    Ok(Outcome::new()
        .set("subjects", json!(forecasts.len()))
        .set("abstained", json!(forecasts.iter().filter(|f| !f.is_available()).count()))
        .set("forecasts", serde_json::to_value(&forecasts).map_err(|e| format!("horizon: {e}"))?)
        .blob("predictions", Blob::new(Media::Text, out.into_bytes())))
}

/// One request's answer: a JSON line per subject.
fn render(req: &Request, members: &[(&Saved, &[Scored])]) -> ActionResult {
    if let Some(histories) = &req.histories {
        return render_forecasts(histories, req, members);
    }
    render_subjects(req, members)
}

/// The assessment of the least-supported member: an ensemble is only as
/// supported as its worst member says.
fn weakest<'a>(views: &Views<'a>) -> &'a Scored {
    views
        .iter()
        .map(|(_, s)| *s)
        .max_by(|a, b| {
            a.assessment
                .ood_score
                .partial_cmp(&b.assessment.ood_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .expect("a model has at least one member")
}

fn render_subjects(req: &Request, members: &[(&Saved, &[Scored])]) -> ActionResult {
    let codes = &members[0].0.vocab.codes;
    let forecasts: Vec<(&str, Vec<Vec<f64>>)> = match &req.forecast {
        None => Vec::new(),
        Some(_) if members.len() > 1 => {
            return Err(crate::lifecycle::invalid("horizon: forecast: an ensemble's members forecast apart; predict with one member"))
        }
        Some(f) => f
            .variables
            .iter()
            .map(|v| members[0].0.forecast_quantiles(&req.subjects, v, f.ahead, &f.levels).map(|q| (v.as_str(), q)))
            .collect::<Result<_, _>>()
            .map_err(|e| crate::lifecycle::invalid(format!("horizon: forecast: {e}")))?,
    };
    let n = members.len() as f64;
    let (mut out, mut abstained) = (String::new(), 0);
    for (i, s) in req.subjects.iter().enumerate() {
        let views: Views = members.iter().map(|(saved, scored)| (*saved, &scored[i])).collect();
        let assessment = &weakest(&views).assessment;
        let mut support = json!({
            "supported": assessment.supported,
            "ood_score": assessment.ood_score,
            "warnings": assessment.warnings,
        });
        if !assessment.advisories.is_empty() {
            support["advisories"] = json!(assessment.advisories);
        }
        if views.iter().any(|(_, v)| v.assessment.abstains(req.max_ood_score)) {
            abstained += 1;
            let line = json!({
                "subject_id": s.subject_id,
                "risk": "unavailable",
                "reason": "insufficient support",
                "support": support,
            });
            out.push_str(&line.to_string());
            out.push('\n');
            continue;
        }
        let cif_at = |k: usize, t: f64| views.iter().map(|(_, v)| v.curves.cif(k, t)).sum::<f64>() / n;
        let cif: serde_json::Map<String, Value> = codes
            .iter()
            .enumerate()
            .map(|(k, code)| (code.clone(), json!(req.times.iter().map(|&t| cif_at(k, t)).collect::<Vec<_>>())))
            .collect();
        let mut line = json!({
            "subject_id": s.subject_id,
            "times": req.times,
            "survival": req.times.iter().map(|&t| views.iter().map(|(_, v)| v.curves.survival(t)).sum::<f64>() / n).collect::<Vec<_>>(),
            "cif": cif,
            "support": support,
        });
        if req.next_events {
            let group = &members[0].0.vocab.next_events;
            let at = |k: usize, t: f64| views.iter().filter_map(|(_, v)| v.next.as_ref()).map(|c| c.cif(k, t)).sum::<f64>() / n;
            line["next_event"] = Value::Object(
                group.iter().enumerate().map(|(k, code)| (code.clone(), json!(req.times.iter().map(|&t| at(k, t)).collect::<Vec<_>>()))).collect(),
            );
        }
        if !forecasts.is_empty() {
            line["forecast"] = Value::Object(forecasts.iter().map(|(v, q)| (v.to_string(), json!(q[i]))).collect());
            if let Some(f) = &req.forecast {
                line["forecast_ahead"] = json!(f.ahead);
                line["forecast_levels"] = json!(f.levels);
            }
        }
        if members.len() > 1 {
            // The disagreement between the models trained apart.
            let extreme = |pick: fn(f64, f64) -> f64, start: f64| -> serde_json::Map<String, Value> {
                codes
                    .iter()
                    .enumerate()
                    .map(|(k, code)| {
                        let at = req.times.iter().map(|&t| views.iter().map(|(_, v)| v.curves.cif(k, t)).fold(start, pick));
                        (code.clone(), Value::Array(at.map(|x| json!(x)).collect()))
                    })
                    .collect()
            };
            line["ensemble"] = json!({
                "members": members.len(),
                "cif_min": extreme(f64::min, f64::INFINITY),
                "cif_max": extreme(f64::max, f64::NEG_INFINITY),
            });
        }
        if views.iter().any(|(saved, _)| saved.calibration.is_some()) {
            // `null` where any member is not calibrated at the horizon: absent,
            // never 0.
            let per_code = |pick: &dyn Fn(Calibrated) -> Option<Value>, mean: &dyn Fn(Vec<Value>) -> Value| -> serde_json::Map<String, Value> {
                codes
                    .iter()
                    .enumerate()
                    .map(|(k, code)| {
                        let at = req.times.iter().map(|&t| {
                            let each: Option<Vec<Value>> = views
                                .iter()
                                .map(|(saved, v)| pick(saved.calibration.as_ref()?.apply(code, t, v.curves.cif(k, t))?))
                                .collect();
                            each.map_or(Value::Null, mean)
                        });
                        (code.clone(), Value::Array(at.collect()))
                    })
                    .collect()
            };
            let mean_of = |each: Vec<Value>| json!(each.iter().filter_map(Value::as_f64).sum::<f64>() / n);
            let mean_pair = |each: Vec<Value>| {
                let end = |j: usize| each.iter().filter_map(|v| v[j].as_f64()).sum::<f64>() / n;
                json!([end(0), end(1)])
            };
            line["cif_calibrated"] = Value::Object(per_code(&|c| Some(json!(c.risk)), &mean_of));
            line["cif_interval"] =
                Value::Object(per_code(&|c| c.interval.map(|(lo, hi)| json!([lo, hi])), &mean_pair));
        }
        out.push_str(&line.to_string());
        out.push('\n');
    }
    Ok(Outcome::new()
        .set("subjects", json!(req.subjects.len()))
        .set("abstained", json!(abstained))
        .blob("predictions", Blob::new(Media::Text, out.into_bytes())))
}

/// `predict` on a loaded model or ensemble: the work every surface shares.
pub fn predict(loaded: &impl Members, inv: &Invocation) -> ActionResult {
    predict_batch(loaded, std::slice::from_ref(inv))
        .pop()
        .ok_or_else(|| "horizon: no result".to_string())?
}

/// Several `predict` requests through ONE forward pass over all their
/// subjects (in device batches of the model's batch size; once per member of
/// an ensemble), the curves split back per request, in order. A request that
/// cannot be answered - a missing or malformed file, a time outside the model
/// fails alone: the others get their answers. A subject's curves never
/// depend on the others in the pass (padding and neighbours are masked), so
/// each answer equals the request run by itself.
pub fn predict_batch(loaded: &impl Members, invs: &[Invocation]) -> Vec<ActionResult> {
    let lead = &loaded.members()[0];
    // A cancelled request fails alone, before its subjects join the shared forward.
    // A request refused for what it carries is the caller's to fix (`lifecycle::invalid`); a cancelled one is not.
    let parsed: Vec<Result<Request, String>> = invs.iter().map(|inv| inv.cancel.check().and_then(|()| parse_request(lead, inv).map_err(crate::lifecycle::invalid))).collect();
    let subjects: Vec<Subject> = parsed
        .iter()
        .flatten()
        .flat_map(|r| r.subjects.iter().cloned())
        .collect();
    let scored: Result<Vec<Vec<Scored>>, String> = loaded
        .members()
        .iter()
        .map(|m| m.score(&subjects, &AssessOptions::default()))
        .collect();
    let scored = match scored {
        Ok(c) => c,
        // Every subject was validated at parse time, so this is a device
        // failure: it is every valid request's failure, reported as such.
        Err(e) => {
            return parsed
                .into_iter()
                .map(|r| r.and_then(|_| Err(format!("horizon: {e}"))))
                .collect()
        }
    };
    let mut from = 0;
    parsed
        .into_iter()
        .map(|req| {
            let req = req?;
            let range = from..from + req.subjects.len();
            from = range.end;
            let members: Vec<(&Saved, &[Scored])> = loaded
                .members()
                .iter()
                .zip(&scored)
                .map(|(saved, s)| (saved, &s[range.clone()]))
                .collect();
            render(&req, &members)
        })
        .collect()
}

/// The model loaded on first use, kept with the directory it came from.
type Hot = Arc<capability::hot::Hot<String, Loaded>>;

/// The executable timeline model behind the manifest. Construction is free:
/// the model loads on the first `predict` and stays resident until another
/// directory is asked for.
#[derive(Default)]
pub struct HorizonProvider {
    hot: Hot,
}

impl HorizonProvider {
    pub fn new() -> HorizonProvider {
        HorizonProvider::default()
    }
}

impl Provider for HorizonProvider {
    fn manifest(&self) -> Manifest {
        manifest()
    }
    fn action(&self, name: &str) -> Option<Arc<dyn Action>> {
        match name {
            "predict" => Some(Arc::new(PredictAction { hot: self.hot.clone() })),
            "train" => Some(Arc::new(TrainAction)),
            "eval" => Some(Arc::new(EvalAction)),
            "calibrate" => Some(Arc::new(CalibrateAction)),
            _ => None,
        }
    }
}

struct PredictAction {
    hot: Hot,
}

impl Action for PredictAction {
    fn spec(&self) -> ActionSpec {
        predict_spec()
    }

    fn run(&self, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
        inv.cancel.check()?;
        let dir = inv
            .get_str("weights")
            .ok_or("horizon: missing required param 'weights'")?;
        self.hot.try_get(
            dir.clone(),
            || Loaded::load(Path::new(&dir), &crate::placement::Placement::Process).map_err(|e| format!("horizon: {e}")),
            |loaded| {
                progress(Progress::step(1, 1, "predict"));
                predict(loaded, inv)
            },
        )
    }
}

/// `train`: no model is loaded; see [`crate::lifecycle`].
struct TrainAction;

impl Action for TrainAction {
    fn spec(&self) -> ActionSpec {
        train_spec()
    }
    fn run(&self, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
        inv.cancel.check()?;
        lifecycle::train(inv, progress)
    }
}

struct EvalAction;

impl Action for EvalAction {
    fn spec(&self) -> ActionSpec {
        eval_spec()
    }
    fn run(&self, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
        inv.cancel.check()?;
        let dir = inv.get_str("weights").ok_or("horizon: missing required param 'weights'")?;
        let loaded = Loaded::load(Path::new(&dir), &crate::placement::Placement::Process).map_err(|e| format!("horizon: {e}"))?;
        lifecycle::eval(&loaded, inv, progress)
    }
}

struct CalibrateAction;

impl Action for CalibrateAction {
    fn spec(&self) -> ActionSpec {
        calibrate_spec()
    }
    fn run(&self, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
        inv.cancel.check()?;
        lifecycle::calibrate(inv, progress)
    }
}
