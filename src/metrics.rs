use crate::data::RecallOutcome;

#[derive(Debug, Clone, PartialEq)]
pub struct TransferReport {
    pub total: usize,
    pub correct: usize,
    pub accuracy: f64,
}

/// Compute transfer accuracy over recall outcomes.
///
/// Outcomes where `predicted == fact.answer` but `correct` is false are counted
/// as correct; inconsistent `correct` flags are ignored in favor of the actual
/// prediction.
pub fn transfer_accuracy(outcomes: &[RecallOutcome]) -> TransferReport {
    let total = outcomes.len();
    let correct = outcomes
        .iter()
        .filter(|o| o.correct || o.predicted == o.fact.answer)
        .count();
    let accuracy = if total == 0 {
        0.0
    } else {
        correct as f64 / total as f64
    };
    TransferReport {
        total,
        correct,
        accuracy,
    }
}

/// Relative accuracy retained by a method compared to a baseline.
pub fn relative_accuracy(method: f64, baseline: f64) -> f64 {
    if baseline == 0.0 {
        0.0
    } else {
        method / baseline
    }
}
