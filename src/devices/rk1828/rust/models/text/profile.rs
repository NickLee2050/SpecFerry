//! Supported deployment contracts for the common four-card text runners.
//! Capabilities describe an adapter, not performance or device qualification.
use super::TextModel;
use crate::runtime::Result;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Precision {
    W4A16,
    W6A16,
    W8A16,
}

impl Precision {
    pub fn label(self) -> &'static str {
        match self {
            Self::W4A16 => "W4A16",
            Self::W6A16 => "W6A16",
            Self::W8A16 => "W8A16",
        }
    }
}

#[derive(Clone, Copy)]
pub struct TextProfile {
    pub model: TextModel,
    pub capacity: usize,
    pub precision: Precision,
}

impl TextProfile {
    pub fn parse(header: &str) -> Result<Self> {
        let body = header
            .strip_prefix("specferry-")
            .and_then(|s| s.strip_suffix("-v1"))
            .ok_or("Unknown text package version")?;
        let (name, precision) = body.rsplit_once('-').ok_or("Missing text precision")?;
        let (model, capacity) = name.rsplit_once("-c").ok_or("Missing text capacity")?;
        let model = match model {
            "qwen35-9b" => TextModel::Qwen35,
            "gemma4-e4b" => TextModel::Gemma4,
            "gemma4-12b" => TextModel::Gemma4Unified,
            "gemma4-14b-a4b" => TextModel::Gemma4Moe,
            _ => return Err("Unknown text model".into()),
        };
        let capacity = match capacity {
            "128" => 128,
            "512" => 512,
            "1024" => 1024,
            "2048" => 2048,
            _ => return Err("Unsupported text capacity".into()),
        };
        let precision = match precision {
            "w4a16" => Precision::W4A16,
            "w6a16" if capacity >= 512 => Precision::W6A16,
            "w8a16" if capacity >= 512 => Precision::W8A16,
            _ => return Err("Unsupported text precision for model and capacity".into()),
        };
        Ok(Self {
            model,
            capacity,
            precision,
        })
    }

    pub fn supports_pipeline(self) -> bool {
        self.model == TextModel::Qwen35
    }

    pub fn supports_wide(self, rows: usize) -> bool {
        match (self.model, self.precision, self.capacity) {
            (TextModel::Gemma4, _, c) => rows > 1 && super::rows::e4b_rows(c, rows),
            (TextModel::Gemma4Unified, Precision::W4A16, 512 | 1024 | 2048) => {
                matches!(rows, 64 | 128)
            }
            _ => false,
        }
    }

    pub fn requires_packed_bank(self) -> bool {
        self.model == TextModel::Gemma4 && self.capacity >= 512
    }

    pub fn vocabulary(self) -> (u32, &'static [u32]) {
        (self.model.vocabulary(), self.model.stop_ids())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precision_does_not_imply_a_wide_bank() {
        for (precision, wide) in [("w4a16", true), ("w6a16", false), ("w8a16", false)] {
            let profile =
                TextProfile::parse(&format!("specferry-gemma4-12b-c512-{precision}-v1")).unwrap();
            assert_eq!(profile.supports_wide(128), wide);
            assert!(!profile.supports_pipeline());
        }
        let readers = TextProfile::parse("specferry-gemma4-e4b-c512-w4a16-v1").unwrap();
        assert!(readers.requires_packed_bank());
        assert!(readers.supports_wide(128));
        assert!(!readers.supports_wide(64));
        let qwen = TextProfile::parse("specferry-qwen35-9b-c512-w6a16-v1").unwrap();
        assert!(qwen.supports_pipeline());
        assert!(!qwen.supports_wide(128));
        assert!(TextProfile::parse("specferry-qwen35-9b-c128-w6a16-v1").is_err());
    }
}
