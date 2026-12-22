// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for reproducible pretraining runs for
// its clients. If your team needs expertise in learning-rate and weight-decay
// schedules for large-model training then you can procure our services by
// sending an email to info@swedishembedded.com.

//! Learning-rate and weight-decay schedules as factors of a run's base values.
//!
//! A schedule is a pure function of the run's position, so a resumed run
//! continues it from the position its state recorded and needs no state of its
//! own. The position is counted in applied updates (`unit: "steps"`, 0-based:
//! the first update is at 0) or in the tokens those updates were drawn over
//! (`unit: "tokens"`: rows x block x accumulation x ranks per update), so a
//! skipped step consumes neither. The learning rate of an update is
//! `lr * lr_factor(position)` and its weight decay `weight_decay *
//! weight_decay_factor(position)`; a parameter group scales both further.
//!
//! The curves (each a factor, 1 at the peak):
//!
//! - `constant`: 1.
//! - `linear`: a ramp `(p + 1) / warmup` over `warmup`, then a straight line from 1 at `warmup` to `final_factor` at
//!   `total`, held after.
//! - `warmup_cosine`: the same ramp, then a half cosine from 1 to `final_factor` at `total`.
//! - `wsd` (warmup-stable-decay): the ramp, 1 for `stable`, then a `decay`-long fall to `final_factor` shaped
//!   `linear`, `cosine` or `sqrt` (`1 - sqrt(x)`), held after.
//! - `piecewise`: straight lines between `points` `[position, factor]` (positions increasing), held beyond the ends.
//! - `cyclic`: the ramp, then a triangle (or cosine) wave between 1 and `low_factor` with period `period`.

/// The most points a piecewise curve takes.
pub const MAX_POINTS: usize = 4096;

/// What a schedule's position counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Unit {
    #[default]
    Steps,
    Tokens,
}

/// The shape of a decay phase.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecayShape {
    #[default]
    Linear,
    Cosine,
    Sqrt,
}

/// The wave of a cyclic schedule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Wave {
    #[default]
    Triangle,
    Cosine,
}

/// A factor curve over the position.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Curve {
    /// A struct variant, so a stray field is refused like any other curve's.
    Constant {},
    Linear {
        #[serde(default)]
        warmup: u64,
        total: u64,
        #[serde(default)]
        final_factor: f32,
    },
    WarmupCosine {
        #[serde(default)]
        warmup: u64,
        total: u64,
        #[serde(default)]
        final_factor: f32,
    },
    Wsd {
        #[serde(default)]
        warmup: u64,
        stable: u64,
        decay: u64,
        #[serde(default)]
        final_factor: f32,
        #[serde(default)]
        decay_shape: DecayShape,
    },
    Piecewise {
        points: Vec<(u64, f32)>,
    },
    Cyclic {
        #[serde(default)]
        warmup: u64,
        period: u64,
        low_factor: f32,
        #[serde(default)]
        wave: Wave,
    },
}

fn ramp(p: u64, warmup: u64) -> Option<f64> {
    (p < warmup).then(|| (p + 1) as f64 / warmup as f64)
}

/// `1` falling to `to` as `x` goes 0 to 1, in `shape`.
fn fall(x: f64, to: f64, shape: DecayShape) -> f64 {
    let x = x.clamp(0.0, 1.0);
    let k = match shape {
        DecayShape::Linear => 1.0 - x,
        DecayShape::Cosine => 0.5 * (1.0 + (std::f64::consts::PI * x).cos()),
        DecayShape::Sqrt => 1.0 - x.sqrt(),
    };
    to + (1.0 - to) * k
}

impl Curve {
    /// The factor at position `p`.
    pub fn at(&self, p: u64) -> f64 {
        match self {
            Curve::Constant {} => 1.0,
            Curve::Linear { warmup, total, final_factor } | Curve::WarmupCosine { warmup, total, final_factor } => {
                if let Some(r) = ramp(p, *warmup) {
                    return r;
                }
                let shape = if matches!(self, Curve::Linear { .. }) { DecayShape::Linear } else { DecayShape::Cosine };
                let span = total.saturating_sub(*warmup).max(1);
                fall((p - warmup) as f64 / span as f64, f64::from(*final_factor), shape)
            }
            Curve::Wsd { warmup, stable, decay, final_factor, decay_shape } => {
                if let Some(r) = ramp(p, *warmup) {
                    return r;
                }
                let start = warmup + stable;
                if p < start {
                    return 1.0;
                }
                fall((p - start) as f64 / (*decay).max(1) as f64, f64::from(*final_factor), *decay_shape)
            }
            Curve::Piecewise { points } => {
                let (first, last) = (points[0], points[points.len() - 1]);
                if p <= first.0 {
                    return f64::from(first.1);
                }
                if p >= last.0 {
                    return f64::from(last.1);
                }
                let i = points.partition_point(|q| q.0 <= p);
                let ((p0, f0), (p1, f1)) = (points[i - 1], points[i]);
                let x = (p - p0) as f64 / (p1 - p0) as f64;
                f64::from(f0) + (f64::from(f1) - f64::from(f0)) * x
            }
            Curve::Cyclic { warmup, period, low_factor, wave } => {
                if let Some(r) = ramp(p, *warmup) {
                    return r;
                }
                let phase = ((p - warmup) % period) as f64 / *period as f64;
                // 0 at the peak, 1 at the trough, back to 0.
                let depth = match wave {
                    Wave::Triangle => 1.0 - (2.0 * phase - 1.0).abs(),
                    Wave::Cosine => 0.5 * (1.0 - (std::f64::consts::TAU * phase).cos()),
                };
                1.0 - (1.0 - f64::from(*low_factor)) * depth
            }
        }
    }

    /// Refuse a curve that cannot be evaluated, naming the field.
    pub fn validate(&self) -> Result<(), String> {
        let factor = |name: &str, f: f32| if f.is_finite() && f >= 0.0 { Ok(()) } else { Err(format!("{name} {f} is not a finite non-negative factor")) };
        match self {
            Curve::Constant {} => Ok(()),
            Curve::Linear { warmup, total, final_factor } | Curve::WarmupCosine { warmup, total, final_factor } => {
                if total <= warmup {
                    return Err(format!("total {total} must be past warmup {warmup}"));
                }
                factor("final_factor", *final_factor)
            }
            Curve::Wsd { decay, final_factor, .. } => {
                if *decay == 0 {
                    return Err("decay must be at least 1".into());
                }
                factor("final_factor", *final_factor)
            }
            Curve::Piecewise { points } => {
                if points.is_empty() || points.len() > MAX_POINTS {
                    return Err(format!("points holds {} entries; 1 to {MAX_POINTS} are accepted", points.len()));
                }
                if points.windows(2).any(|w| w[1].0 <= w[0].0) {
                    return Err("points' positions must increase".into());
                }
                points.iter().try_for_each(|&(_, f)| factor("a point's factor", f))
            }
            Curve::Cyclic { period, low_factor, .. } => {
                if *period == 0 {
                    return Err("period must be at least 1".into());
                }
                factor("low_factor", *low_factor)
            }
        }
    }
}

/// A run's schedule: the learning-rate curve, an optional weight-decay curve, and what their position counts.
#[derive(Clone, Debug, PartialEq)]
pub struct Schedule {
    pub unit: Unit,
    pub lr: Curve,
    /// `None`: the weight decay is constant.
    pub weight_decay: Option<Curve>,
}

impl Schedule {
    /// The served JSON: `{"kind": ..., "unit": "steps"|"tokens", <the curve's fields>, "weight_decay": {"kind": ...}}`.
    pub fn from_json(value: &serde_json::Value) -> Result<Schedule, String> {
        let mut object = value.as_object().cloned().ok_or("schedule: not a JSON object")?;
        let unit = match object.remove("unit") {
            None => Unit::default(),
            Some(u) => serde_json::from_value(u).map_err(|e| format!("schedule.unit: {e}"))?,
        };
        let weight_decay = match object.remove("weight_decay") {
            None => None,
            Some(c) => Some(serde_json::from_value::<Curve>(c).map_err(|e| format!("schedule.weight_decay: {e}"))?),
        };
        let lr: Curve = serde_json::from_value(serde_json::Value::Object(object)).map_err(|e| format!("schedule: {e}"))?;
        let schedule = Schedule { unit, lr, weight_decay };
        schedule.lr.validate().map_err(|e| format!("schedule: {e}"))?;
        if let Some(wd) = &schedule.weight_decay {
            wd.validate().map_err(|e| format!("schedule.weight_decay: {e}"))?;
        }
        Ok(schedule)
    }

    /// The JSON [`Self::from_json`] reads, every default written out.
    pub fn to_json(&self) -> serde_json::Value {
        let mut out = serde_json::to_value(&self.lr).expect("a curve serializes");
        out["unit"] = serde_json::to_value(self.unit).expect("a unit serializes");
        if let Some(wd) = &self.weight_decay {
            out["weight_decay"] = serde_json::to_value(wd).expect("a curve serializes");
        }
        out
    }

    /// The position of an update after `applied` earlier ones, each drawn over `tokens_per_update` tokens.
    pub fn position(&self, applied: u32, tokens_per_update: u64) -> u64 {
        match self.unit {
            Unit::Steps => u64::from(applied),
            Unit::Tokens => u64::from(applied) * tokens_per_update,
        }
    }

    /// The learning rate at `position` from the base `lr`.
    pub fn lr(&self, base: f32, position: u64) -> f32 {
        (f64::from(base) * self.lr.at(position)) as f32
    }

    /// The weight-decay factor at `position` (1 without a weight-decay curve).
    pub fn weight_decay_factor(&self, position: u64) -> f32 {
        self.weight_decay.as_ref().map_or(1.0, |c| c.at(position) as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The factors are f32 constants: 0.1 is `0.1f32`, 1.5e-9 away from the decimal.
    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-7
    }

    /// Spec: each curve takes its defining values at its corners.
    #[test]
    fn curves_take_their_defining_values() {
        let cos = Curve::WarmupCosine { warmup: 10, total: 110, final_factor: 0.1 };
        assert!(close(cos.at(0), 0.1) && close(cos.at(9), 1.0) && close(cos.at(10), 1.0));
        assert!(close(cos.at(60), 0.55) && close(cos.at(110), 0.1) && close(cos.at(500), 0.1));
        let lin = Curve::Linear { warmup: 0, total: 100, final_factor: 0.0 };
        assert!(close(lin.at(0), 1.0) && close(lin.at(25), 0.75) && close(lin.at(100), 0.0));
        let wsd = Curve::Wsd { warmup: 5, stable: 20, decay: 10, final_factor: 0.0, decay_shape: DecayShape::Sqrt };
        assert!(close(wsd.at(4), 1.0) && close(wsd.at(24), 1.0) && close(wsd.at(25), 1.0) && close(wsd.at(35), 0.0));
        assert!(close(wsd.at(29), 1.0 - 0.4f64.sqrt()));
        let pw = Curve::Piecewise { points: vec![(0, 0.0), (10, 1.0), (30, 0.5)] };
        assert!(close(pw.at(5), 0.5) && close(pw.at(20), 0.75) && close(pw.at(99), 0.5));
        let cyc = Curve::Cyclic { warmup: 0, period: 10, low_factor: 0.2, wave: Wave::Triangle };
        assert!(close(cyc.at(0), 1.0) && close(cyc.at(5), 0.2) && close(cyc.at(10), 1.0) && close(cyc.at(15), 0.2));
    }

    /// Spec: the served JSON parses with its defaults, round-trips, and malformed curves are refused by field.
    #[test]
    fn schedules_parse_round_trip_and_refuse_by_field() {
        let s = Schedule::from_json(&serde_json::json!({"kind": "wsd", "unit": "tokens", "warmup": 4, "stable": 8, "decay": 4, "weight_decay": {"kind": "linear", "total": 16}})).unwrap();
        assert_eq!(s.unit, Unit::Tokens);
        assert_eq!(Schedule::from_json(&s.to_json()).unwrap(), s);
        assert_eq!(s.position(3, 1024), 3072);
        assert!((s.weight_decay_factor(8) - 0.5).abs() < 1e-7);
        for bad in [
            serde_json::json!({"kind": "warmup_cosine", "warmup": 10, "total": 5}),
            serde_json::json!({"kind": "wsd", "stable": 1, "decay": 0}),
            serde_json::json!({"kind": "piecewise", "points": [[5, 1.0], [5, 0.5]]}),
            serde_json::json!({"kind": "constant", "peak": 3}),
            serde_json::json!({"kind": "cosine"}),
            serde_json::json!({"kind": "constant", "unit": "epochs"}),
        ] {
            assert!(Schedule::from_json(&bad).is_err(), "{bad} was accepted");
        }
    }
}
