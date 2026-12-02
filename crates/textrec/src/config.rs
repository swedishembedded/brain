// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for reading text in images - plates,
// labels, meters, serial numbers - for its clients. If your team needs
// expertise in compact text recognizers then you can procure our services by
// sending an email to info@swedishembedded.com.

//! What a text recognizer is: its architecture family, its input geometry and
//! its alphabet. The config is the checkpoint's header; everything else about
//! the network follows from it.

use serde::{Deserialize, Serialize};

/// The recognizer families. Each is a fully convolutional trunk that keeps
/// width resolution (one CTC frame per `stride` input columns) and pools the
/// height away, followed by a 1x1 classifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Arch {
    /// VGG-style dense 3x3 conv stacks with ReLU (CRNN's trunk without the RNN).
    Crnn,
    /// ConvNeXt-style mixing: a patch stem, then 7x7 depthwise + LayerNorm +
    /// inverted-bottleneck blocks with residuals (SVTR's local mixing, convolutional).
    Mixer,
    /// LCNet/MobileNet-style depthwise-separable blocks with hard-swish: the
    /// smallest and cheapest of the three.
    Lcnet,
}

impl Arch {
    pub const NAMES: [&'static str; 3] = ["crnn", "mixer", "lcnet"];

    pub fn parse(name: &str) -> Result<Arch, String> {
        match name {
            "crnn" => Ok(Arch::Crnn),
            "mixer" => Ok(Arch::Mixer),
            "lcnet" => Ok(Arch::Lcnet),
            other => Err(format!("unknown text recognizer arch {other:?} (expected crnn|mixer|lcnet)")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Arch::Crnn => "crnn",
            Arch::Mixer => "mixer",
            Arch::Lcnet => "lcnet",
        }
    }
}

/// The checkpoint header.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextRecConfig {
    pub arch: Arch,
    /// Input height and width in pixels; both multiples of [`Self::STRIDE`].
    pub height: u32,
    pub width: u32,
    /// Channel width multiplier's base: the first stage's channels.
    pub base: u32,
    /// The characters it reads; class 0 is the CTC blank, `charset[i]` is class `i + 1`.
    pub charset: String,
}

impl TextRecConfig {
    /// Input columns per CTC frame.
    pub const STRIDE: u32 = 4;

    pub fn new(arch: Arch, height: u32, width: u32, charset: &str) -> Result<TextRecConfig, String> {
        let base = match arch {
            Arch::Crnn => 32,
            Arch::Mixer => 64,
            Arch::Lcnet => 16,
        };
        let cfg = TextRecConfig { arch, height, width, base, charset: charset.into() };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Every geometric and alphabet requirement the network relies on.
    pub fn validate(&self) -> Result<(), String> {
        if self.height < 16 || self.height > 256 || !self.height.is_multiple_of(Self::STRIDE) {
            return Err(format!("height {} must be a multiple of {} in 16..=256", self.height, Self::STRIDE));
        }
        if self.width < 32 || self.width > 2048 || !self.width.is_multiple_of(Self::STRIDE) {
            return Err(format!("width {} must be a multiple of {} in 32..=2048", self.width, Self::STRIDE));
        }
        if !(4..=512).contains(&self.base) {
            return Err(format!("base width {} must be in 4..=512", self.base));
        }
        data::vision::Charset::new(&self.charset).map(|_| ())
    }

    /// CTC frames per line.
    pub fn frames(&self) -> u32 {
        self.width / Self::STRIDE
    }

    /// Classes including the blank.
    pub fn classes(&self) -> u32 {
        self.charset.chars().count() as u32 + 1
    }

    /// The longest label the frames can align: `2L + 1 <= T` covers repeated characters.
    pub fn max_label(&self) -> u32 {
        (self.frames() - 1) / 2
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self).expect("config serializes")
    }

    pub fn from_json(v: &serde_json::Value) -> Result<TextRecConfig, String> {
        let cfg: TextRecConfig = serde_json::from_value(v.clone()).map_err(|e| format!("text recognizer config: {e}"))?;
        cfg.validate()?;
        Ok(cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_config_round_trips_and_derives_its_frames() {
        let c = TextRecConfig::new(Arch::Lcnet, 48, 160, "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ").unwrap();
        assert_eq!((c.frames(), c.classes(), c.max_label()), (40, 37, 19));
        assert_eq!(TextRecConfig::from_json(&c.to_json()).unwrap(), c);
    }

    #[test]
    fn bad_geometry_and_alphabets_are_refused() {
        assert!(TextRecConfig::new(Arch::Crnn, 30, 160, "AB").is_err());
        assert!(TextRecConfig::new(Arch::Crnn, 48, 161, "AB").is_err());
        assert!(TextRecConfig::new(Arch::Crnn, 48, 160, "AA").is_err());
        let mut v = TextRecConfig::new(Arch::Mixer, 48, 160, "AB").unwrap().to_json();
        v["extra"] = serde_json::json!(1);
        assert!(TextRecConfig::from_json(&v).is_err());
    }
}
